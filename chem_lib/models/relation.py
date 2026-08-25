
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F



class MLP(nn.Module):
    def __init__(self, inp_dim, hidden_dim, num_layers, batch_norm=False, dropout=0.):
        super(MLP, self).__init__()
        layer_list = OrderedDict()
        in_dim = inp_dim
        for l in range(num_layers):
            layer_list['fc{}'.format(l)] = nn.Linear(in_dim, hidden_dim)
            if l < num_layers - 1:
                if batch_norm:
                    layer_list['norm{}'.format(l)] = nn.BatchNorm1d(num_features=hidden_dim)
                layer_list['relu{}'.format(l)] = nn.LeakyReLU()
                if dropout > 0:
                    layer_list['drop{}'.format(l)] = nn.Dropout(p=dropout)
            in_dim = hidden_dim
        if num_layers > 0:
            self.network = nn.Sequential(layer_list)
        else:
            self.network = nn.Identity()

    def forward(self, emb):
        out = self.network(emb)
        return out

class Attention(nn.Module):
    """
    Obtained from: github.com:rwightman/pytorch-image-models
    """
    def __init__(self, dim, num_heads=1, attention_dropout=0.1, projection_dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_drop = nn.Dropout(attention_dropout)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return x

class ContextMLP(nn.Module):
    def __init__(self, inp_dim, hidden_dim, num_layers, pre_fc=0, batch_norm=False, dropout=0., ctx_head=1):
        super(ContextMLP, self).__init__()
        self.pre_fc = pre_fc  # 0, 1
        in_dim = inp_dim
        out_dim = hidden_dim
        if self.pre_fc:
            hidden_dim = int(hidden_dim // 2)
            self.attn_layer = Attention(hidden_dim, num_heads=ctx_head, attention_dropout=dropout)
            self.mlp_proj = MLP(inp_dim=inp_dim, hidden_dim=hidden_dim, num_layers=num_layers,
                batch_norm=batch_norm, dropout=dropout)
        else:
            self.attn_layer = Attention(inp_dim)
            inp_dim = int(inp_dim * 2)
            self.mlp_proj = MLP(inp_dim=inp_dim, hidden_dim=hidden_dim, num_layers=num_layers,
                batch_norm=batch_norm, dropout=dropout)

    def forward(self, s_emb, q_emb):
        if self.pre_fc:
            s_emb = self.mlp_proj(s_emb)
            q_emb = self.mlp_proj(q_emb)
        n_support = s_emb.size(0)
        n_query = q_emb.size(0)

        s_emb_rep = s_emb.unsqueeze(0).repeat(n_query, 1, 1)
        q_emb_rep = q_emb.unsqueeze(1)
        all_emb = torch.cat((s_emb_rep, q_emb_rep), 1)
        orig_all_emb = all_emb

        n_shot = int(n_support // 2)
        neg_proto_emb = all_emb[:, :n_shot].mean(1).unsqueeze(1).repeat(1, n_support + 1, 1)
        pos_proto_emb = all_emb[:, n_shot:2*n_shot].mean(1).unsqueeze(1).repeat(1, n_support + 1, 1)
        all_emb = torch.stack((all_emb, neg_proto_emb, pos_proto_emb), -2)

        q, s, n, d = all_emb.shape
        x = all_emb.reshape((q * s, n, d))
        attn_x = self.attn_layer(x)
        attn_x = attn_x.reshape((q, s, n, d))
        all_emb = attn_x[:, :, 0, ]

        all_emb = torch.cat([all_emb, orig_all_emb], dim=-1)

        if not self.pre_fc:
            all_emb = self.mlp_proj(all_emb)

        s_emb_map = all_emb[:, :-1, :]
        q_emb_map = all_emb[:, -1, :]

        return s_emb_map, q_emb_map


class EnhancedMatchingAttention(nn.Module):
    """
    Matching Attention with optional tricks.

    Trick 1: Label-Aware Value Modulation  V = s_emb * (1 + label_emb)
    Trick 2: L2 Normalize Q/K before attention

    When all tricks are OFF, this degenerates to plain Q-K attention
    with V = s_emb and fixed temperature 1/sqrt(d).

    Args:
        dim: embedding dimension
        attention_dropout: dropout rate for attention weights
        use_projection: whether to use learnable Q/K projections
        use_label_modulation: Trick 1 switch (default True)
        use_l2_normalize_qk: Trick 2 switch (default True)
    """

    def __init__(
        self,
        dim,
        attention_dropout=0.1,
        use_projection=False,
        use_label_modulation=True,
        use_l2_normalize_qk=True,
    ):
        super().__init__()
        self.dim = dim
        self.use_projection = use_projection
        self.use_label_modulation = use_label_modulation
        self.use_l2_normalize_qk = use_l2_normalize_qk
        self.scale = dim ** -0.5

        # Trick 1: Label embedding for value modulation (only when enabled)
        if self.use_label_modulation:
            self.label_embedding = nn.Embedding(num_embeddings=2, embedding_dim=dim)
            nn.init.normal_(self.label_embedding.weight, mean=0.0, std=0.02)

        # Optional Q/K projections
        if use_projection:
            self.q_proj = nn.Linear(dim, dim)
            self.k_proj = nn.Linear(dim, dim)
            self._init_projection_weights()

        self.attn_drop = nn.Dropout(attention_dropout)

    def _init_projection_weights(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.zeros_(self.k_proj.bias)

    def forward(self, q_emb, s_emb, s_label):
        """
        Args
        ----
        q_emb:   [B, D]  query feature
        s_emb:   [B, N, D]  support features
        s_label: [B, N]  support labels ({0,1} or {-1,+1})

        Returns
        -------
        matching_emb: [B, D]  matching representation
        attn:         [B, N]  attention weights
        """
        B, N, D = s_emb.shape

        # Label index conversion (only needed if label modulation is active)
        if self.use_label_modulation:
            s_label = s_label.reshape(B, N)
            if torch.any(s_label < 0):
                label_index = ((s_label + 1) // 2).long()
            else:
                label_index = s_label.long()
            label_index = label_index.to(s_emb.device)

        # Q / K
        if self.use_projection:
            Q = self.q_proj(q_emb)
            K = self.k_proj(s_emb)
        else:
            Q = q_emb
            K = s_emb

        # Trick 2: L2 normalize
        if self.use_l2_normalize_qk:
            Q = F.normalize(Q, p=2, dim=-1)
            K = F.normalize(K, p=2, dim=-1)

        Q = Q.unsqueeze(1)  # [B, 1, D]

        # Attention scores with fixed temperature 1/sqrt(d)
        attn_score = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, 1, N]

        attn = F.softmax(attn_score, dim=-1)
        attn = self.attn_drop(attn)

        # Value computation
        if self.use_label_modulation:
            label_emb = self.label_embedding(label_index)  # [B, N, D]
            V = s_emb * (1.0 + label_emb)
        else:
            V = s_emb

        # Weighted aggregation
        matching_emb = torch.matmul(attn, V).squeeze(1)  # [B, D]

        return matching_emb, attn.squeeze(1)


class AdaptiveLayerFusion(nn.Module):
    """
    Adaptive fusion for hierarchical matching.

    Different queries can assign different importance
    to different GNN layers.

    query_results:   list of [B, D]
    matching_results: list of [B, D]

    output:
        fused_matching: [B, D]
        layer_weights:  [B, L]
    """

    def __init__(self, dim, hidden_dim=None, dropout=0.1):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = dim

        self.score_net = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, query_results, matching_results):
        assert len(query_results) == len(matching_results)

        layer_scores = []
        for q_l, m_l in zip(query_results, matching_results):
            layer_input = torch.cat([q_l, m_l], dim=-1)  # [B, 2D]
            score = self.score_net(layer_input)  # [B, 1]
            layer_scores.append(score)

        layer_scores = torch.cat(layer_scores, dim=1)  # [B, L]
        layer_weights = F.softmax(layer_scores, dim=1)

        matching_stack = torch.stack(matching_results, dim=1)  # [B, L, D]
        fused_matching = torch.sum(
            matching_stack * layer_weights.unsqueeze(-1), dim=1
        )  # [B, D]

        return fused_matching, layer_weights
