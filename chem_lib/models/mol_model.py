import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import GNN_Encoder
from .relation import MLP, ContextMLP, EnhancedMatchingAttention, AdaptiveLayerFusion


class ContextAwareRelationNet(nn.Module):
    def __init__(self, args):
        super(ContextAwareRelationNet, self).__init__()
        self.gpu_id = args.gpu_id

        # configurable dimensions
        self.matching_dim = getattr(args, 'matching_dim', 128)
        self.matching_dropout = getattr(args, 'matching_dropout', 0.1)

        # sanity check: map_dim must match matching_dim
        assert args.map_dim == self.matching_dim, \
            f"map_dim ({args.map_dim}) must equal matching_dim ({self.matching_dim})"

        self.mol_encoder = GNN_Encoder(num_layer=args.enc_layer, emb_dim=args.emb_dim, JK=args.JK,
                                       drop_ratio=args.dropout, graph_pooling=args.enc_pooling, gnn_type=args.enc_gnn,
                                       batch_norm=args.enc_batch_norm)
        if args.pretrained:
            model_file = args.pretrained_weight_path
            if args.enc_gnn != 'gin':
                temp = model_file.split('/')
                model_file = '/'.join(temp[:-1]) + '/' + args.enc_gnn + '_' + temp[-1]
            print('load pretrained model from', model_file)
            self.mol_encoder.from_pretrained(model_file, self.gpu_id)

        self.encode_projection = ContextMLP(inp_dim=args.emb_dim, hidden_dim=args.map_dim, num_layers=args.map_layer,
                                batch_norm=args.batch_norm, dropout=args.map_dropout,
                                pre_fc=args.map_pre_fc, ctx_head=args.ctx_head)

        self.matching_layer = EnhancedMatchingAttention(
            dim=self.matching_dim,
            attention_dropout=self.matching_dropout,
            use_projection=False,
            use_label_modulation=bool(getattr(args, 'use_label_modulation', 1)),
            use_l2_normalize_qk=bool(getattr(args, 'use_l2_normalize_qk', 1)),
        )

        self.layer_fusion = AdaptiveLayerFusion(
            dim=self.matching_dim,
            hidden_dim=self.matching_dim,
            dropout=self.matching_dropout
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(self.matching_dim * 2),
            nn.Linear(self.matching_dim * 2, self.matching_dim),
            nn.ReLU(),
            nn.Dropout(self.matching_dropout),
            nn.Linear(self.matching_dim, 2)
        )

    def _make_s_pesdo_label(self, s_data, n_query):
        """Create support pseudo labels repeated for n_query batch dimension."""
        s_pesdo_label = torch.where(
            s_data.y == 1,
            torch.tensor(1, device=s_data.y.device),
            torch.tensor(-1, device=s_data.y.device)
        )
        return s_pesdo_label.unsqueeze(0).repeat(n_query, 1)

    def forward(self, s_data, q_data, s_label=None, q_pred_adj=False):
        s_emb, s_emb_list = self.mol_encoder(s_data.x, s_data.edge_index, s_data.edge_attr, s_data.batch)
        q_emb, q_emb_list = self.mol_encoder(q_data.x, q_data.edge_index, q_data.edge_attr, q_data.batch)

        n_query = q_data.y.size(0)
        s_pesdo_label = self._make_s_pesdo_label(s_data, n_query)

        matching_results = []
        q_results = []
        for s_emb_i, q_emb_i in zip(s_emb_list, q_emb_list):
            s_emb_map, q_emb_map = self.encode_projection(s_emb_i, q_emb_i)
            matching_emb, attn = self.matching_layer(
                q_emb=q_emb_map,
                s_emb=s_emb_map,
                s_label=s_pesdo_label
            )
            matching_results.append(matching_emb)
            q_results.append(q_emb_map)

        fused_matching, layer_weights = self.layer_fusion(
            query_results=q_results,
            matching_results=matching_results
        )

        q_final = q_results[-1]
        q_final_emb = torch.cat([q_final, fused_matching], dim=-1)

        # s_final_emb uses duplicated s_emb_map as a placeholder;
        #       consider computing proper support matching context in the future
        s_final_emb = torch.cat([s_emb_map, s_emb_map], dim=-1)

        q_logits = self.classifier(q_final_emb)
        s_logits = self.classifier(s_final_emb)

        return s_logits, q_logits

    def forward_query_loader(self, s_data, q_loader, s_label=None, q_pred_adj=False):
        s_emb, s_emb_list = self.mol_encoder(s_data.x, s_data.edge_index, s_data.edge_attr, s_data.batch)
        y_true_list = []
        q_emb_final_list = []

        for q_data in q_loader:
            q_data = q_data.to(s_emb.device)
            y_true_list.append(q_data.y)
            n_query = q_data.y.size(0)
            s_pesdo_label = self._make_s_pesdo_label(s_data, n_query)

            q_emb, q_emb_list = self.mol_encoder(q_data.x, q_data.edge_index, q_data.edge_attr, q_data.batch)

            matching_results = []
            q_results = []

            for s_emb_i, q_emb_i in zip(s_emb_list, q_emb_list):
                s_emb_map, q_emb_map = self.encode_projection(s_emb_i, q_emb_i)
                matching_emb, attn = self.matching_layer(
                    q_emb=q_emb_map,
                    s_emb=s_emb_map,
                    s_label=s_pesdo_label
                )
                matching_results.append(matching_emb)
                q_results.append(q_emb_map)

            fused_matching, layer_weights = self.layer_fusion(
                query_results=q_results,
                matching_results=matching_results
            )

            q_final = q_results[-1]
            q_final_emb = torch.cat([q_final, fused_matching], dim=-1)
            q_emb_final_list.append(q_final_emb)

        all_q_emb = torch.cat(q_emb_final_list, dim=0)  # [total_Q, matching_dim*2]

        # same s_final_emb placeholder as in forward()
        s_final_emb = torch.cat([s_emb_map, s_emb_map], dim=-1)

        q_logits = self.classifier(all_q_emb)
        s_logit = self.classifier(s_final_emb)
        y_true = torch.cat(y_true_list, 0)

        sup_labels = {'support': s_data.y, 'query': y_true_list}

        return s_logit, q_logits, y_true, sup_labels
