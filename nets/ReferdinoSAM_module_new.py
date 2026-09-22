import math
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from functools import partial
import torch.utils.checkpoint as cp
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttention
from timm.models.layers import DropPath

import torch.nn.functional as F
from torch.nn.init import normal_
from mmdet.models.layers import SinePositionalEncoding



def PosEncoding(feats, pos):
    if pos is not None:
        return feats + pos
    else:
        return feats


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout, out_dim=None, act='gelu'):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU() if act == 'gelu' else nn.ReLU()
        if out_dim is None:
            out_dim = dim
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    @property
    def unwrapped(self):
        return self

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention module for both image and text
    """

    def __init__(self, q_dim, k_dim, embed_dim, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_dim = q_dim
        self.k_dim = k_dim

        assert (
                self.head_dim * self.num_heads == self.embed_dim
        ), f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`: {self.num_heads})."
        self.scale = self.head_dim ** (-0.5)
        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.Linear(self.q_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.k_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.k_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.q_dim)
        self._reset_parameters()

    def extra_repr(self):
        return 'num_heads={}'.format(self.num_heads)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _reset_parameters(self):
        trunc_normal_(self.q_proj.weight)
        trunc_normal_(self.k_proj.weight)
        trunc_normal_(self.v_proj.weight)
        trunc_normal_(self.out_proj.weight)
        self.q_proj.bias.data.fill_(0)
        self.k_proj.bias.data.fill_(0)
        self.v_proj.bias.data.fill_(0)
        self.out_proj.bias.data.fill_(0)

    def forward(self, q, k, v, attention_mask=None, return_attention=False):
        bsz, tgt_len, embed_dim = q.size()

        query_states = self.q_proj(q) * self.scale
        key_states = self._shape(self.k_proj(k), -1, bsz)  # [B, num_heads, src_len, head_dim]
        value_states = self._shape(self.v_proj(v), -1, bsz)  # [B, num_heads, src_len, head_dim]

        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)  # [B*num_heads, tgt_len, head_dim]
        key_states = key_states.view(*proj_shape)  # [B*num_heads, src_len, head_dim]
        value_states = value_states.view(*proj_shape)  # [B*num_heads, src_len, head_dim]

        src_len = key_states.size(1)
        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))  # [B*num_heads, tgt_len, src_len]

        if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz * self.num_heads, tgt_len, src_len)}, but is {attn_weights.size()}"
            )

        if attention_mask is not None:
            # [bsz, src_len]
            assert (attention_mask.dim() == 2)

            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, src_len]
            attention_mask = attention_mask.expand(bsz, 1, tgt_len, src_len)

            if attention_mask.size() != (bsz, 1, tgt_len, src_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}"
                )
            # attention_mask = attention_mask.masked_fill(attention_mask == 0, float("-inf"))
            # attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) + attention_mask
            attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights.masked_fill(attention_mask == 0, float("-inf"))
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        attn_weights = nn.functional.softmax(attn_weights, dim=-1)

        if return_attention:
            # this operation is a bit akward, but it's required to
            # make sure that attn_weights keeps its gradient.
            # In order to do so, attn_weights have to reshaped
            # twice and have to be reused in the following
            attn_weights_reshaped = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights_reshaped.view(bsz * self.num_heads, tgt_len, src_len)
        else:
            attn_weights_reshaped = None

        attn_probs = self.dropout(attn_weights)

        attn_output = torch.bmm(attn_probs, value_states)

        if attn_output.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, tgt_len, self.head_dim)}, but is {attn_output.size()}"
            )

        attn_output = attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)

        attn_output = self.out_proj(attn_output)

        # return attn_output, attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
        return attn_output, attn_weights


class MultiScaleAttention(nn.Module):
    """
    Multi-scale multi-head attention module for both image and text
    """

    def __init__(self, q_dim, k_dim, embed_dim, num_heads, num_levels=1, dropout=0.1):
        super(MultiScaleAttention, self).__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.head_dim = embed_dim // num_heads
        self.q_dim = q_dim
        self.k_dim = k_dim

        assert (
                self.head_dim * self.num_heads == self.embed_dim
        ), f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`: {self.num_heads})."
        self.scale = self.head_dim ** (-0.5)
        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.Linear(self.q_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.k_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.k_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.q_dim)
        self.level_weights = nn.Linear(self.q_dim, self.num_heads * self.num_levels)

        self._reset_parameters()

    def extra_repr(self):
        return 'num_heads={}'.format(self.num_heads)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _reset_parameters(self):
        trunc_normal_(self.q_proj.weight, std=.02)
        trunc_normal_(self.k_proj.weight, std=.02)
        trunc_normal_(self.v_proj.weight, std=.02)
        trunc_normal_(self.out_proj.weight, std=.02)
        trunc_normal_(self.level_weights.weight, std=.02)
        self.q_proj.bias.data.fill_(0)
        self.k_proj.bias.data.fill_(0)
        self.v_proj.bias.data.fill_(0)
        self.out_proj.bias.data.fill_(0)
        self.level_weights.bias.data.fill_(0)

    def ms_attention(self, q, k, v, level_weights, k_spatial_shapes, attention_mask=None, return_attention=False):
        bsz, tgt_len, embed_dim = q.size()
        key_states = self._shape(k, -1, bsz)  # [B, num_heads, src_len, head_dim]
        value_states = self._shape(v, -1, bsz)  # [B, num_heads, src_len, head_dim]

        q_states = self._shape(q, tgt_len, bsz)  # [B, num_heads, tgt_len, head_dim]

        src_len = key_states.size(2)
        attn_weights = torch.matmul(q_states, key_states.transpose(2, 3))  # [B, num_heads, tgt_len, src_len]

        if attention_mask is not None:
            # [bsz, src_len]
            assert (attention_mask.dim() == 2)

            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, src_len]
            attention_mask = attention_mask.expand(bsz, 1, tgt_len, src_len)

            if attention_mask.size() != (bsz, 1, tgt_len, src_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}"
                )
            attn_weights = attn_weights.masked_fill(attention_mask == 0, float("-inf"))

        attn_weights_list = attn_weights.split([H_ * W_ for H_, W_ in k_spatial_shapes], dim=-1)
        level_weights = level_weights.reshape(bsz, tgt_len, self.num_heads, 1, self.num_levels).transpose(1,
                                                                                                          2)  # [B, num_heads, tgt_len, 1, num_levels]
        level_weights = level_weights.softmax(-1)
        attn_weights = torch.cat([nn.functional.softmax(attn_weights_list[i], dim=-1) * level_weights[..., i] for i in
                                  range(self.num_levels)], dim=-1)

        attn_probs = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_probs, value_states)  # [B, num_heads, tgt_len, head_dim]

        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)
        return attn_output, attn_weights

    def forward(self, q, k, v, k_spatial_shapes, attention_mask=None, return_attention=False):
        level_weights = self.level_weights(q)
        q = self.q_proj(q) * self.scale
        k = self.k_proj(k)
        v = self.v_proj(v)

        attn_output, attn_weights = self.ms_attention(q, k, v, level_weights, k_spatial_shapes, attention_mask,
                                                      return_attention)
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights


class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.zeros((x.size(0), x.size(2), x.size(3)), device=x.device, dtype=torch.bool)
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).view(x.size(0), -1, self.num_pos_feats * 2)  # [B,(HxW),C]
        return pos


class VLBiAttnLayer(nn.Module):
    def __init__(self, v_dim, l_dim, inner_dim=1024, heads=16, n_levels=1, mlp_ratio=2,
                 dropout=0., norm_layer=nn.LayerNorm, with_gamma=False, init_value=1.0, with_post_norm=True):
        super().__init__()
        self.with_post_norm = with_post_norm
        self.l2v_cross_attn = MultiScaleAttention(l_dim, v_dim, inner_dim, num_heads=heads, num_levels=n_levels,
                                                  dropout=dropout)
        self.p2l_cross_attn = MultiHeadAttention(l_dim, l_dim, inner_dim, num_heads=heads, dropout=dropout)
        self.v2l_cross_attn = MultiHeadAttention(v_dim, l_dim, inner_dim, num_heads=heads, dropout=dropout)

        self.prompt_mlp = FeedForward(l_dim, int(l_dim * mlp_ratio), dropout, act='gelu')
        self.vis_mlp = FeedForward(v_dim, int(v_dim * mlp_ratio), dropout, act='gelu')

        self.with_gamma = with_gamma
        if with_gamma:
            self.gamma_v2l = nn.Parameter(init_value * torch.ones((1, 1, v_dim)), requires_grad=True)
            self.gamma_l2v = nn.Parameter(init_value * torch.ones((1, 1, l_dim)), requires_grad=True)

        self.v_norm1 = norm_layer(v_dim)
        if self.with_post_norm:
            self.v_norm2 = norm_layer(v_dim)

        self.v_drop1 = nn.Dropout(dropout)
        self.v_drop2 = nn.Dropout(dropout)

        self.l_norm1 = norm_layer(l_dim)
        self.l_norm2 = norm_layer(l_dim)
        self.l_norm3 = norm_layer(l_dim)

        self.l_drop1 = nn.Dropout(dropout)
        self.l_drop2 = nn.Dropout(dropout)
        self.l_drop3 = nn.Dropout(dropout)
        self.init_weights()

    def extra_repr(self):
        return 'with_gamma={}'.format(self.with_gamma)

    def init_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        self.apply(_init_weights)

    def forward(self, vis, lang, prompts, lang_mask, spatial_shapes, vis_pos=None, vis_padding_mask=None, **kwargs):
        '''
            - vis: :math:`(N, L, E)` where L is the sequence length, N is the batch size, E is
            the embedding dimension.
            - lang: :math:`(N, S, E)`, where S is the sequence length, N is the batch size, E is
            the embedding dimension.
            - prompts: :math:`(N, P, E)` where P is the source sequence length, N is the batch size, E is
            the embedding dimension.
            - lang_mask :math:`(N, S)` where N is the batch size, S is the source sequence length.
            If a ByteTensor is provided, the zero positions will be ignored while the position
            with the non-zero positions will be unchanged.
            - vis_pos: :math:`(N, L, E)` where L is the sequence length, N is the batch size, E is
            the embedding dimension.
            - vis_padding_mask :math:`(N, L)` where N is the batch size, L is the source sequence length.
            If a ByteTensor is provided, the non-zero positions will be ignored while the position
            with the zero positions will be unchanged.
        '''
        batch_size = lang.shape[0]
        text_length = lang.shape[1]
        if prompts is not None:
            prompted_lang = torch.cat([lang, prompts], dim=1)
            prompted_lang_mask = torch.cat([lang_mask, lang_mask.new_ones((batch_size, prompts.shape[1]))], dim=1)
        else:
            prompted_lang = lang
            prompted_lang_mask = lang_mask
        if vis_padding_mask is None:
            vis_padding_mask = vis.new_zeros((vis.shape[0], vis.shape[1]))

        # Lang self attn
        _prompted_lang = self.l_norm2(prompted_lang)
        _prompted_lang = \
        self.p2l_cross_attn(q=_prompted_lang, k=_prompted_lang, v=_prompted_lang, attention_mask=prompted_lang_mask)[0]
        prompted_lang = prompted_lang + self.l_drop2(_prompted_lang)

        # L2V cross attn
        _prompted_lang = self.l_norm1(prompted_lang)
        _prompted_lang = \
        self.l2v_cross_attn(q=_prompted_lang, k=PosEncoding(vis, vis_pos), v=vis, k_spatial_shapes=spatial_shapes,
                            attention_mask=(1 - vis_padding_mask.byte()))[0]
        if self.with_gamma:
            _prompted_lang = _prompted_lang * self.gamma_l2v
        prompted_lang = prompted_lang + self.l_drop1(_prompted_lang)

        # Lang FFN
        _prompted_lang = self.l_norm3(prompted_lang)
        _prompted_lang = self.prompt_mlp(_prompted_lang)
        prompted_lang = prompted_lang + self.l_drop3(_prompted_lang)

        # V2L cross attn
        _vis = self.v_norm1(vis)
        _vis = self.v2l_cross_attn(q=PosEncoding(_vis, vis_pos), k=prompted_lang, v=prompted_lang,
                                   attention_mask=prompted_lang_mask)[0]
        if self.with_gamma:
            _vis = _vis * self.gamma_v2l
        vis = vis + self.v_drop1(_vis)

        # Visual FFN
        _vis = self.v_norm2(vis)
        _vis = self.vis_mlp(_vis)
        vis = vis + self.v_drop2(_vis)
        # if self.with_post_norm:
        #     vis = self.v_norm2(vis)

        if prompts is not None:
            lang = prompted_lang[:, :text_length]
            prompts = prompted_lang[:, text_length:]
        else:
            lang = prompted_lang

        return vis, lang, prompts


class PromptAttnLayer(nn.Module):
    def __init__(self, p_dim, v_dim, l_dim, heads=16, n_levels=3, mlp_ratio=4,
                 dropout=0., norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.p2v_cross_attn = MultiScaleAttention(p_dim, v_dim, p_dim, num_heads=heads, num_levels=n_levels,
                                                  dropout=dropout)
        self.p2l_cross_attn = MultiHeadAttention(p_dim, l_dim, p_dim, num_heads=heads, dropout=dropout)
        self.p_self_attn = MultiHeadAttention(p_dim, p_dim, p_dim, num_heads=heads, dropout=dropout)
        self.prompt_mlp = FeedForward(p_dim, int(p_dim * mlp_ratio), dropout, act='gelu')

        self.norm1 = norm_layer(p_dim)
        self.norm2 = norm_layer(p_dim)
        self.norm3 = norm_layer(p_dim)
        self.norm4 = norm_layer(p_dim)

        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)
        self.drop4 = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        self.apply(_init_weights)

    def forward(self, prompts, vis, lang, lang_mask, spatial_shapes, prompt_pos=None, vis_pos=None,
                vis_padding_mask=None):
        if vis_padding_mask is None:
            vis_padding_mask = vis.new_zeros((vis.shape[0], vis.shape[1]))

        _prompts = self.norm1(prompts)
        _prompts = self.p_self_attn(q=PosEncoding(_prompts, prompt_pos), k=PosEncoding(_prompts, prompt_pos), v=_prompts)[
            0]
        prompts = prompts + self.drop1(_prompts)


        _prompts = self.norm3(prompts)
        _prompts = self.p2l_cross_attn(q=PosEncoding(_prompts, prompt_pos), k=lang, v=lang, attention_mask=lang_mask)[0]
        prompts = prompts + self.drop3(_prompts)
        
        _prompts = self.norm2(prompts)
        _prompts = self.p2v_cross_attn(q=PosEncoding(_prompts, prompt_pos), k=PosEncoding(vis, vis_pos), v=vis,
                                       k_spatial_shapes=spatial_shapes, attention_mask=(1 - vis_padding_mask.byte()))[0]
        prompts = prompts + self.drop2(_prompts)

        # prompt FFN
        _prompts = self.norm4(prompts)
        _prompts = self.prompt_mlp(_prompts)
        prompts = prompts + self.drop4(_prompts)

        return prompts


class PromptInitLayer(nn.Module):
    def __init__(self, p_dim, heads=16, mlp_ratio=4, dropout=0., norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.p_self_attn = MultiHeadAttention(p_dim, p_dim, p_dim, num_heads=heads, dropout=dropout)
        self.p2l_cross_attn = MultiHeadAttention(p_dim, p_dim, p_dim, num_heads=heads, dropout=dropout)
        self.prompt_mlp = FeedForward(p_dim, int(p_dim * mlp_ratio), dropout, act='gelu')

        self.norm1 = norm_layer(p_dim)
        self.norm3 = norm_layer(p_dim)
        self.norm4 = norm_layer(p_dim)

        self.drop1 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)
        self.drop4 = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        self.apply(_init_weights)

    def forward(self, prompts, lang, prompt_pos=None):
        _prompts = self.norm1(prompts)
        _prompts = self.p_self_attn(q=PosEncoding(_prompts, prompt_pos), k=PosEncoding(_prompts, prompt_pos), v=_prompts)[
            0]
        prompts = prompts + self.drop1(_prompts)

        _prompts = self.norm3(prompts)
        _prompts = self.p2l_cross_attn(q=PosEncoding(_prompts, prompt_pos), k=lang, v=lang)[0]
        prompts = prompts + self.drop3(_prompts)

        # prompt FFN
        _prompts = self.norm4(prompts)
        _prompts = self.prompt_mlp(_prompts)
        prompts = prompts + self.drop4(_prompts)

        return prompts


class MemoryPromptInitLayer(nn.Module):
    def __init__(self, p_dim, memory_dim=1024, heads=8, mlp_ratio=4, dropout=0.,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.memory_proj = nn.Sequential(
            nn.Linear(memory_dim, p_dim),
            nn.GELU(),
            nn.Linear(p_dim, p_dim),
        )
        self.pos_type_embed = nn.Parameter(torch.zeros(1, 1, p_dim))
        self.neg_type_embed = nn.Parameter(torch.zeros(1, 1, p_dim))
        self.pos_cross_attn = MultiHeadAttention(p_dim, p_dim, p_dim, num_heads=heads, dropout=dropout)
        self.neg_cross_attn = MultiHeadAttention(p_dim, p_dim, p_dim, num_heads=heads, dropout=dropout)
        self.prompt_mlp = FeedForward(p_dim, int(p_dim * mlp_ratio), dropout, act='gelu')
        self.norm_pos = norm_layer(p_dim)
        self.norm_neg = norm_layer(p_dim)
        self.norm_ffn = norm_layer(p_dim)
        self.drop_pos = nn.Dropout(dropout)
        self.drop_neg = nn.Dropout(dropout)
        self.drop_ffn = nn.Dropout(dropout)
        self.memory_gate = nn.Parameter(torch.tensor(0.1))
        self.init_weights()

    def init_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        self.apply(_init_weights)
        nn.init.normal_(self.pos_type_embed, std=.02)
        nn.init.normal_(self.neg_type_embed, std=.02)

    def forward(self, sparse_prompts, memory_pos=None, memory_neg=None, prompt_pos=None):
        if memory_pos is None or memory_neg is None or sparse_prompts.shape[1] < 2:
            return sparse_prompts

        memory_pos = self.memory_proj(memory_pos.to(device=sparse_prompts.device, dtype=sparse_prompts.dtype))
        memory_neg = self.memory_proj(memory_neg.to(device=sparse_prompts.device, dtype=sparse_prompts.dtype))
        pos_prompts = sparse_prompts[:, :-1, :] + self.pos_type_embed
        neg_prompts = sparse_prompts[:, -1:, :] + self.neg_type_embed
        pos_prompt_pos = prompt_pos[:, :-1, :] if prompt_pos is not None else None
        neg_prompt_pos = prompt_pos[:, -1:, :] if prompt_pos is not None else None

        _pos_prompts = self.norm_pos(pos_prompts)
        _pos_prompts = self.pos_cross_attn(
            q=PosEncoding(_pos_prompts, pos_prompt_pos),
            k=memory_pos,
            v=memory_pos,
        )[0]
        pos_prompts = pos_prompts + self.drop_pos(self.memory_gate * _pos_prompts)

        _neg_prompts = self.norm_neg(neg_prompts)
        _neg_prompts = self.neg_cross_attn(
            q=PosEncoding(_neg_prompts, neg_prompt_pos),
            k=memory_neg,
            v=memory_neg,
        )[0]
        neg_prompts = neg_prompts + self.drop_neg(self.memory_gate * _neg_prompts)

        sparse_prompts = torch.cat([pos_prompts, neg_prompts], dim=1)
        _sparse_prompts = self.norm_ffn(sparse_prompts)
        _sparse_prompts = self.prompt_mlp(_sparse_prompts)
        sparse_prompts = sparse_prompts + self.drop_ffn(_sparse_prompts)
        return sparse_prompts


#########
def get_reference_points(spatial_shapes, device):
    reference_points_list = []
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device))
        ref_y = ref_y.reshape(-1)[None] / H_
        ref_x = ref_x.reshape(-1)[None] / W_
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None]
    return reference_points


def deform_inputs(h1, w1, h2, w2, device):
    spatial_shapes = torch.as_tensor([(h1 // 8, w1 // 8),
                                      (h1 // 16, w1 // 16),
                                      (h1 // 32, w1 // 32)],
                                     dtype=torch.long, device=device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h2, w2)], device)
    # reference_points = get_reference_points([(h1 // 8, w1 // 8),
    #                                          (h1 // 16, w1 // 16),
    #                                          (h1 // 32, w1 // 32)], device)
    deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

    spatial_shapes = torch.as_tensor([(h2, w2)], dtype=torch.long, device=device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h1 // 8, w1 // 8),
                                             (h1 // 16, w1 // 16),
                                             (h1 // 32, w1 // 32)], device)
    deform_inputs2 = [reference_points, spatial_shapes, level_start_index]

    return deform_inputs1, deform_inputs2


def deform_inputsv2(h1, w1, h2, w2, device):
    spatial_shapes = torch.as_tensor([(h1 // 8, w1 // 8),
                                      (h1 // 16, w1 // 16),
                                      (h1 // 32, w1 // 32)],
                                     dtype=torch.long, device=device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    # reference_points = get_reference_points([(h2, w2)], device)
    reference_points = get_reference_points([(h1 // 8, w1 // 8),
                                             (h1 // 16, w1 // 16),
                                             (h1 // 32, w1 // 32)], device)
    deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

    spatial_shapes = torch.as_tensor([(h2, w2)], dtype=torch.long, device=device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h1 // 8, w1 // 8),
                                             (h1 // 16, w1 // 16),
                                             (h1 // 32, w1 // 32)], device)
    deform_inputs2 = [reference_points, spatial_shapes, level_start_index]

    return deform_inputs1, deform_inputs2


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        n = N // 21
        x1 = x[:, 0:16 * n, :].transpose(1, 2).view(B, C, H * 2, W * 2).contiguous()
        x2 = x[:, 16 * n:20 * n, :].transpose(1, 2).view(B, C, H, W).contiguous()
        x3 = x[:, 20 * n:, :].transpose(1, 2).view(B, C, H // 2, W // 2).contiguous()
        x1 = self.dwconv(x1).flatten(2).transpose(1, 2)
        x2 = self.dwconv(x2).flatten(2).transpose(1, 2)
        x3 = self.dwconv(x3).flatten(2).transpose(1, 2)
        x = torch.cat([x1, x2, x3], dim=1)
        return x


class LayerNorm(nn.Module):
    """ LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-5, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))  # beta
        self.bias = nn.Parameter(torch.zeros(normalized_shape))  # gamma
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x, dummy_tensor=False):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]
            return x


class MedNeXtBlock(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 exp_r: int = 4,
                 kernel_size: int = 7,
                 do_res: int = True,
                 norm_type: str = 'group',
                 n_groups: int or None = None,
                 dim='3d',
                 grn=False
                 ):

        super().__init__()

        self.do_res = do_res

        assert dim in ['2d', '3d']
        self.dim = dim
        if self.dim == '2d':
            conv = nn.Conv2d
        elif self.dim == '3d':
            conv = nn.Conv3d

        # First convolution layer with DepthWise Convolutions
        self.conv1 = conv(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=in_channels if n_groups is None else n_groups,
        )

        # Normalization Layer. GroupNorm is used by default.
        if norm_type == 'group':
            self.norm = nn.GroupNorm(
                num_groups=in_channels,
                num_channels=in_channels
            )
        elif norm_type == 'layer':
            self.norm = LayerNorm(
                normalized_shape=in_channels,
                data_format='channels_first'
            )

        # Second convolution (Expansion) layer with Conv3D 1x1x1
        self.conv2 = conv(
            in_channels=in_channels,
            out_channels=exp_r * in_channels,
            kernel_size=1,
            stride=1,
            padding=0
        )

        # GeLU activations
        self.act = nn.GELU()

        # Third convolution (Compression) layer with Conv3D 1x1x1
        self.conv3 = conv(
            in_channels=exp_r * in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0
        )

        self.grn = grn
        if grn:
            if dim == '3d':
                self.grn_beta = nn.Parameter(torch.zeros(1, exp_r * in_channels, 1, 1, 1), requires_grad=True)
                self.grn_gamma = nn.Parameter(torch.zeros(1, exp_r * in_channels, 1, 1, 1), requires_grad=True)
            elif dim == '2d':
                self.grn_beta = nn.Parameter(torch.zeros(1, exp_r * in_channels, 1, 1), requires_grad=True)
                self.grn_gamma = nn.Parameter(torch.zeros(1, exp_r * in_channels, 1, 1), requires_grad=True)

    def forward(self, x, dummy_tensor=None):

        x1 = x
        x1 = self.conv1(x1)
        x1 = self.act(self.conv2(self.norm(x1)))
        if self.grn:
            # gamma, beta: learnable affine transform parameters
            # X: input of shape (N,C,H,W,D)
            if self.dim == '3d':
                gx = torch.norm(x1, p=2, dim=(-3, -2, -1), keepdim=True)
            elif self.dim == '2d':
                gx = torch.norm(x1, p=2, dim=(-2, -1), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
            x1 = self.grn_gamma * (x1 * nx) + self.grn_beta + x1
        x1 = self.conv3(x1)
        if self.do_res:
            x1 = x + x1
        return x1


class MedNeXtDownBlock(MedNeXtBlock):

    def __init__(self, in_channels, out_channels, exp_r=4, kernel_size=7,
                 do_res=False, norm_type='group', dim='3d', grn=False, stride: int or list = 2):

        super().__init__(in_channels, out_channels, exp_r, kernel_size,
                         do_res=False, norm_type=norm_type, dim=dim,
                         grn=grn)

        if dim == '2d':
            conv = nn.Conv2d
        elif dim == '3d':
            conv = nn.Conv3d
        self.resample_do_res = do_res
        if do_res:
            self.res_conv = conv(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=stride
            )

        self.conv1 = conv(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=in_channels,
        )

    def forward(self, x, dummy_tensor=None):

        x1 = super().forward(x)

        if self.resample_do_res:
            res = self.res_conv(x)
            x1 = x1 + res

        return x1


class SpatialPriorModule(nn.Module):
    def __init__(self, inplanes=64, embed_dim=384, with_cp=False, norm_layer=nn.SyncBatchNorm, use_c1_proj=True):
        super().__init__()
        self.with_cp = with_cp
        self.use_c1_proj = use_c1_proj
        # self.layer_norm1 = nn.GroupNorm(1, embed_dim, eps=1e-6)
        self.layer_norm2 = partial(nn.LayerNorm, eps=1e-6)(embed_dim)
        self.layer_norm3 = partial(nn.LayerNorm, eps=1e-6)(embed_dim)
        self.layer_norm4 = partial(nn.LayerNorm, eps=1e-6)(embed_dim)

        self.stem = nn.Conv2d(3, inplanes // 4, kernel_size=1)
        self.conv0 = nn.Sequential(*[
            MedNeXtBlock(
                in_channels=inplanes // 4,
                out_channels=inplanes // 4,
                exp_r=2,
                kernel_size=3,
                do_res=True,
                norm_type='group',
                dim='2d',
                grn=False
                )
            for i in range(2)]
        )
        self.down_0 = MedNeXtDownBlock(
            in_channels=inplanes // 4,
            out_channels=inplanes // 2,
            exp_r=2,
            kernel_size=3,
            do_res=True,
            norm_type='group',
            dim='2d',
            grn=False,
            stride=2
        )
        self.conv1 = nn.Sequential(*[
            MedNeXtBlock(
                in_channels=inplanes // 2,
                out_channels=inplanes // 2,
                exp_r=2,
                kernel_size=3,
                do_res=True,
                norm_type='group',
                dim='2d',
                grn=False
                )
            for i in range(2)]
        )
        self.down_1 = MedNeXtDownBlock(
            in_channels=inplanes // 2,
            out_channels=inplanes,
            exp_r=2,
            kernel_size=3,
            do_res=True,
            norm_type='group',
            dim='2d',
            grn=False,
            stride=2
        )
        self.conv2 = nn.Sequential(*[
            MedNeXtBlock(
                in_channels=inplanes,
                out_channels=inplanes,
                exp_r=2,
                kernel_size=3,
                do_res=True,
                norm_type='group',
                dim='2d',
                grn=False
                )
            for i in range(2)]
        )
        self.down_2 = MedNeXtDownBlock(
            in_channels=inplanes,
            out_channels=2 * inplanes,
            exp_r=2,
            kernel_size=3,
            do_res=True,
            norm_type='group',
            dim='2d',
            grn=False,
            stride=2
        )
        self.conv3 = nn.Sequential(*[
            MedNeXtBlock(
                in_channels=2 * inplanes,
                out_channels=2 * inplanes,
                exp_r=2,
                kernel_size=3,
                do_res=True,
                norm_type='group',
                dim='2d',
                grn=False
                )
            for i in range(2)]
        )
        self.down_3 = MedNeXtDownBlock(
            in_channels=2 * inplanes,
            out_channels=4 * inplanes,
            exp_r=2,
            kernel_size=3,
            do_res=True,
            norm_type='group',
            dim='2d',
            grn=False,
            stride=2
        )
        self.conv4 = nn.Sequential(*[
            MedNeXtBlock(
                in_channels=4 * inplanes,
                out_channels=4 * inplanes,
                exp_r=2,
                kernel_size=3,
                do_res=True,
                norm_type='group',
                dim='2d',
                grn=False
                )
            for i in range(2)]
        )
        self.down_4 = MedNeXtDownBlock(
            in_channels=4 * inplanes,
            out_channels=8 * inplanes,
            exp_r=2,
            kernel_size=3,
            do_res=True,
            norm_type='group',
            dim='2d',
            grn=False,
            stride=2
        )
        if use_c1_proj:
            self.fc1 = nn.Conv2d(inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc2 = nn.Conv2d(2 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc3 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc4 = nn.Conv2d(8 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):

        def _inner_forward(x):
            x = self.stem(x)
            x = self.conv0(x)
            x = self.down_0(x)
            x = self.conv1(x)
            c1 = self.down_1(x)
            x = self.conv2(c1)
            c2 = self.down_2(x)
            x = self.conv3(c2)
            c3 = self.down_3(x)
            x = self.conv4(c3)
            c4 = self.down_4(x)
            if self.use_c1_proj:
                c1 = self.fc1(c1)
            c2 = self.fc2(c2)
            c3 = self.fc3(c3)
            c4 = self.fc4(c4)

            bs, dim, _, _ = c2.shape
            # c1 = c1.view(bs, dim, -1).transpose(1, 2)  # 4s
            c2 = c2.view(bs, dim, -1).transpose(1, 2)  # 8s
            c2 = self.layer_norm2(c2)
            c3 = c3.view(bs, dim, -1).transpose(1, 2)  # 16s
            c3 = self.layer_norm3(c3)
            c4 = c4.view(bs, dim, -1).transpose(1, 2)  # 32s
            c4 = self.layer_norm4(c4)

            return c1, c2, c3, c4

        if self.with_cp and x.requires_grad:
            outs = cp.checkpoint(_inner_forward, x)
        else:
            outs = _inner_forward(x)
        return outs


class Extractor(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, n_levels=1, deform_ratio=1.0,
                 with_cffn=True, cffn_ratio=0.25, drop=0., drop_path=0.,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), with_cp=False, v_pre_norm=False):
        super().__init__()
        self.query_norm = norm_layer(dim)
        if v_pre_norm:
            self.value_norm = norm_layer(dim)
        self.attn = MultiScaleDeformableAttention(embed_dims=dim, num_levels=n_levels, num_heads=num_heads,
                                                  dropout=drop,
                                                  num_points=n_points, value_proj_ratio=deform_ratio, batch_first=True)
        self.with_cffn = with_cffn
        self.with_cp = with_cp
        self.v_pre_norm = v_pre_norm
        if with_cffn:
            self.ffn = ConvFFN(in_features=dim, hidden_features=int(dim * cffn_ratio), drop=drop)
            self.ffn_norm = norm_layer(dim)
            self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index, H, W, query_pos=None):

        def _inner_forward(query, feat):
            dtype = query.dtype
            if self.v_pre_norm:
                value = self.value_norm(feat)
            else:
                value = feat
            self.attn.float()
            attn = self.attn(query=query.to(torch.float), query_pos=query_pos,
                             value=value.to(torch.float), key_padding_mask=None,
                             reference_points=reference_points.to(torch.float), spatial_shapes=spatial_shapes,
                             level_start_index=level_start_index)
            query = attn.to(dtype)
            query = self.query_norm(query)
            if self.with_cffn:
                query = query + self.drop_path(self.ffn(query, H, W))
                query = self.ffn_norm(query)
            return query

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)

        return query


class Injector(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, n_levels=1, deform_ratio=1.0,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), init_values=0., with_cp=False):
        super().__init__()
        self.with_cp = with_cp
        self.query_norm = norm_layer(dim)
        self.attn = MultiScaleDeformableAttention(embed_dims=dim, num_levels=n_levels, num_heads=num_heads, dropout=0.,
                                                  num_points=n_points, value_proj_ratio=deform_ratio, batch_first=True)
        self.gamma = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index):

        def _inner_forward(query, feat):
            dtype = query.dtype
            self.attn.float()
            attn = self.attn(query=self.query_norm(query).to(torch.float),           # query=self.query_norm(query).to(torch.float),
                             identity=torch.zeros_like(query, dtype=torch.float32, requires_grad=False),
                             value=feat.to(torch.float), key_padding_mask=None,
                             reference_points=reference_points.to(torch.float), spatial_shapes=spatial_shapes,
                             level_start_index=level_start_index, )
            return query + self.gamma * attn.to(dtype)
            return attn.to(dtype)

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)

        return query


class InteractionBlock(nn.Module):
    def __init__(self, dim, lang_dim, vl_dim=1024, num_heads=6, vl_heads=16, n_points=4,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 drop=0., drop_path=0., with_cffn=True, cffn_ratio=0.25, init_values=0.,
                 deform_ratio=1.0, with_cp=False, num_extra_layers=-1):
        super().__init__()
        self.num_extra_layers = num_extra_layers
        self.injector = Injector(dim=dim, n_levels=3, num_heads=num_heads, init_values=init_values,
                                 n_points=n_points, norm_layer=norm_layer, deform_ratio=deform_ratio,
                                 with_cp=with_cp)
        self.extractor = Extractor(dim=dim, n_levels=1, num_heads=num_heads, n_points=n_points,
                                   norm_layer=norm_layer, deform_ratio=deform_ratio, with_cffn=False,
                                   cffn_ratio=cffn_ratio, drop=drop, drop_path=drop_path, with_cp=with_cp,
                                   v_pre_norm=False)     # v_pre_norm=True
        self.vl_extractor = VLBiAttnLayer(dim, lang_dim, vl_dim, vl_heads, n_levels=3, mlp_ratio=cffn_ratio,
                                          dropout=drop, norm_layer=norm_layer, with_gamma=True, with_post_norm=True)
        if num_extra_layers > 0:
            self.extra_extractors = nn.Sequential(*[
                Extractor(dim=dim, n_levels=1, num_heads=num_heads, n_points=n_points,
                          norm_layer=norm_layer, deform_ratio=deform_ratio, with_cffn=False,
                          cffn_ratio=cffn_ratio, drop=drop, drop_path=drop_path, with_cp=with_cp, v_pre_norm=False)
                for i in range(num_extra_layers)
            ])
            self.extra_vl_extractors = nn.Sequential(*[
                VLBiAttnLayer(dim, lang_dim, vl_dim, vl_heads, n_levels=3, mlp_ratio=cffn_ratio, dropout=drop,
                              norm_layer=norm_layer, with_gamma=True, with_post_norm=True)
                for i in range(num_extra_layers)
            ])
        else:
            self.extra_extractors = None
            self.extra_vl_extractors = None

    def forward(self, vit_feats, adapter_feats, lvl_pos_emb, lang_feats, lang_mask, prompts, blocks, deform_inputs1,
                deform_inputs2, H, W):
        b, c, h, w = vit_feats.shape
        vit_feats = vit_feats.permute(0, 2, 3, 1)
        vit_feats = self.injector(query=vit_feats.flatten(1, 2), reference_points=deform_inputs1[0].repeat(1,1,3,1),
                                  feat=adapter_feats, spatial_shapes=deform_inputs1[1],
                                  level_start_index=deform_inputs1[2])
        # vit_feats = vit_feats.reshape(b, h, w, c)

        # for idx, blk in enumerate(blocks):
        #     vit_feats = blk(vit_feats)
        # vit_feats = vit_feats.reshape(b, h, w, c)

        adapter_feats = self.extractor(query=adapter_feats, reference_points=deform_inputs2[0],
                                       feat=vit_feats, spatial_shapes=deform_inputs2[1],
                                       level_start_index=deform_inputs2[2], H=H, W=W)

        adapter_feats, lang_feats, prompts = self.vl_extractor(adapter_feats, lang_feats, prompts, lang_mask=lang_mask,
                                                               reference_points=deform_inputs2[0],
                                                               spatial_shapes=deform_inputs1[1],
                                                               level_start_index=deform_inputs1[2], vis_pos=lvl_pos_emb)

        if self.num_extra_layers > 0:
            for i in range(self.num_extra_layers):
                adapter_feats = self.extra_extractors[i](query=adapter_feats, reference_points=deform_inputs2[0],
                                                         feat=vit_feats, spatial_shapes=deform_inputs2[1],
                                                         level_start_index=deform_inputs2[2], H=H, W=W)
                adapter_feats, lang_feats, prompts = self.extra_vl_extractors[i](adapter_feats, lang_feats, prompts,
                                                                                 lang_mask=lang_mask,
                                                                                 reference_points=deform_inputs2[0],
                                                                                 spatial_shapes=deform_inputs1[1],
                                                                                 level_start_index=deform_inputs1[2],
                                                                                 vis_pos=lvl_pos_emb)

        return vit_feats, adapter_feats, lang_feats, prompts


##################
class ViTAdapter(nn.Module):
    def __init__(self, vis_model, vis_dim, lang_dim, vl_dim, num_prompts=[10, 8], conv_inplane=32, n_points=4,
                 deform_ratio=1.0,
                 deform_num_heads=6, interaction_indexes=None, with_cffn=True, init_values=0.,
                 cffn_ratio=0.25, add_vit_feature=False, drop_path_rate=0., dropout=0.,
                 with_cp=False, with_deconv=True, num_extra_layers=-1, num_prompt_layers=2, using_clip=True):

        super().__init__()
        self.using_clip = using_clip
        self.vis_model = vis_model
        self.drop_path_rate = drop_path_rate
        self.interaction_indexes = interaction_indexes
        self.add_vit_feature = add_vit_feature
        self.with_deconv = with_deconv
        embed_dim = vis_dim
        # out_dim = self.vis_model.out_chans
        out_dim = 256
        self.level_embed = nn.Parameter(torch.zeros(3, embed_dim))
        self.postional_encoding = SinePositionalEncoding(num_feats=embed_dim // 2, normalize=True)
        self.spm = SpatialPriorModule(inplanes=conv_inplane, embed_dim=embed_dim, with_cp=False,
                                      norm_layer=partial(nn.GroupNorm, 1, eps=1e-6), use_c1_proj=False)
        self.lang_prompts = nn.Embedding(num_prompts[0], lang_dim)
        self.interactions = nn.Sequential(*[
            InteractionBlock(embed_dim, lang_dim, vl_dim=vl_dim, num_heads=deform_num_heads, vl_heads=deform_num_heads,
                             n_points=n_points, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                             drop=dropout, drop_path=self.drop_path_rate,
                             with_cffn=with_cffn, cffn_ratio=cffn_ratio, init_values=init_values,
                             deform_ratio=deform_ratio, with_cp=with_cp,
                             num_extra_layers=(num_extra_layers if (i == len(interaction_indexes) - 1) else -1))
            for i in range(len(interaction_indexes))
        ])
        self.adapter_proj = nn.ModuleList([nn.Sequential(nn.Linear(embed_dim, out_dim),
                                                         nn.LayerNorm(out_dim, eps=1e-6)) for i in range(3)])
        self.lang_proj = nn.Sequential(nn.Linear(lang_dim, out_dim),
                                       nn.GELU(),
                                       nn.Linear(out_dim, out_dim),
                                       nn.LayerNorm(out_dim, eps=1e-6))

        self.sparse_prompts = nn.Embedding(num_prompts[1], out_dim)
        self.prompt_pos = nn.Embedding(1 + num_prompts[1], out_dim)
        self.level_embed_prompter = nn.Parameter(torch.zeros(3, out_dim))
        self.postional_encoding_prompter = SinePositionalEncoding(num_feats=out_dim // 2, normalize=True)
        self.prompt_blocks = nn.Sequential(*[
            PromptAttnLayer(out_dim, out_dim, out_dim, heads=8, mlp_ratio=4, n_levels=3,
                            norm_layer=partial(nn.LayerNorm, eps=1e-6))
            for i in range(num_prompt_layers)
        ])
        self.sparse_prompts_initializer = PromptInitLayer(out_dim, heads=8, mlp_ratio=4)
        self.memory_prompts_initializer = MemoryPromptInitLayer(out_dim, memory_dim=vis_dim, heads=8, mlp_ratio=4)

        if with_deconv:
            self.c1_conv = nn.Conv2d(conv_inplane, out_dim, kernel_size=1, bias=False)
            self.c1_norm = nn.GroupNorm(1, out_dim, eps=1e-6)
            self.out_conv = nn.Sequential(
                nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(1, out_dim, eps=1e-6),
                nn.GELU(),
                nn.Conv2d(out_dim, out_dim, kernel_size=1))
            self.c1_conv.apply(self._init_weights)
            self.c1_norm.apply(self._init_weights)
            self.out_conv.apply(self._init_weights)

        self.spm.apply(self._init_weights)
        self.interactions.apply(self._init_weights)
        self.prompt_blocks.apply(self._init_weights)
        self.sparse_prompts_initializer.apply(self._init_weights)
        self.memory_prompts_initializer.apply(self._init_weights)
        self.adapter_proj.apply(self._init_weights)
        self.lang_proj.apply(self._init_weights)
        self.apply(self._init_deform_weights)
        normal_(self.level_embed)
        normal_(self.level_embed_prompter)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm) or isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.GroupNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _init_deform_weights(self, m):
        if isinstance(m, MultiScaleDeformableAttention):
            m.init_weights()  # init_weights defined in MultiScaleDeformableAttention

    def _get_lvl_pos_embed(self, B, H, W):
        dtype = self.level_embed.dtype
        lvl_pos_emb_list = []
        for i in range(3):
            r = 2 ** (i + 3)
            pos_embed = self.postional_encoding(self.level_embed.new_zeros((B, H // r, W // r), dtype=torch.bool)).to(
                dtype)
            curr_lvl_pos_emb = self.level_embed[i] + pos_embed.flatten(2).permute(0, 2, 1)
            lvl_pos_emb_list.append(curr_lvl_pos_emb)
        lvl_pos_emb = torch.cat(lvl_pos_emb_list, dim=1)
        return lvl_pos_emb

    def _get_lvl_pos_embed_prompter(self, B, H, W):
        dtype = self.level_embed_prompter.dtype
        lvl_pos_emb_list = []
        for i in range(3):
            r = 2 ** (i + 3)
            pos_embed = self.postional_encoding_prompter(
                self.level_embed_prompter.new_zeros((B, H // r, W // r), dtype=torch.bool)).to(dtype)
            curr_lvl_pos_emb = self.level_embed_prompter[i] + pos_embed.flatten(2).permute(0, 2, 1)
            lvl_pos_emb_list.append(curr_lvl_pos_emb)
        lvl_pos_emb = torch.cat(lvl_pos_emb_list, dim=1)
        return lvl_pos_emb

    def forward(self, x, lang_feats, lang_mask, memory_pos=None, memory_neg=None):
        H, W = x.shape[-2:]
        bs = x.shape[0]
        h, w = H // 16, W // 16
        vit_h, vit_w = h, w
        # ViT Patch Embedding forward
        # vit_feats = self.vis_model.patch_embed(x)  # [B, vit_h, vit_w, C]
        # bs, vit_h, vit_w, dim = vit_feats.shape
        # if hasattr(self.vis_model, 'pos_embed'):
        #     if self.vis_model.pos_embed is not None:
        #         dtype = vit_feats.dtype
        #         absolute_pos_embed = F.interpolate(self.vis_model.pos_embed.float().permute(0, 3, 1, 2),
        #                                            size=(vit_h, vit_w), mode='bilinear')
        #         vit_feats = vit_feats + absolute_pos_embed.to(dtype).permute(0, 2, 3, 1).contiguous()
        # SPM forward
        c1, c2, c3, c4 = self.spm(x)
        adapter_feats = torch.cat([c2, c3, c4], dim=1)  # [B, HW/8^2+HW/16^2+HW/32^2, D]
        lvl_pos_emb = self._get_lvl_pos_embed(bs, H, W)
        # Interaction
        deform_inputs1, deform_inputs2 = deform_inputs(H, W, vit_h, vit_w, x.device)
        prompts = self.lang_prompts.weight.unsqueeze(0).repeat(bs, 1, 1)  # [B, P, C]                                 # 251017 modifed expand -> repeat .expand(bs, -1, -1)
        vis_model_feats = self.vis_model.get_intermediate_layers(
            x, n=[self.interaction_indexes[0][-1], self.interaction_indexes[1][-1], self.interaction_indexes[2][-1],
                  self.interaction_indexes[3][-1]], reshape=True, norm=True
        )
        for i, layer in enumerate(self.interactions):
            indexes = self.interaction_indexes[i]
            vit_feats, adapter_feats, lang_feats, prompts = layer(vis_model_feats[i], adapter_feats, lvl_pos_emb,
                                                                  lang_feats, lang_mask, prompts,
                                                                  self.vis_model.blocks[indexes[0]:indexes[-1] + 1],
                                                                  deform_inputs1, deform_inputs2, h, w)
        lang_feats = self.lang_proj(lang_feats)

        # Split & Reshape
        c2 = adapter_feats[:, 0:c2.size(1), :]  # [B, HW/8^2, D]
        c3 = adapter_feats[:, c2.size(1):c2.size(1) + c3.size(1), :]  # [B, HW/16^2, D]
        c4 = adapter_feats[:, c2.size(1) + c3.size(1):, :]  # [B, HW/32^2, D]
        c2 = self.adapter_proj[0](c2)
        c3 = self.adapter_proj[1](c3)
        c4 = self.adapter_proj[2](c4)
        adapter_feats = torch.cat([c2, c3, c4], dim=1)

        c2 = c2.transpose(1, 2).view(bs, -1, h * 2, w * 2).contiguous()  # 1/8
        c3 = c3.transpose(1, 2).view(bs, -1, h, w).contiguous()  # 1/16
        c4 = c4.transpose(1, 2).view(bs, -1, h // 2, w // 2).contiguous()  # 1/32
        adapter_feats_list = [c2, c3, c4]
        if self.with_deconv:
            c1 = self.c1_norm(self.c1_conv(c1))
            c1 = c1 + F.interpolate(c2.float(), size=c1.shape[-2:], mode='bilinear', align_corners=False).to(
                c1.dtype)  # 1/4
            c1 = self.out_conv(c1)
            adapter_feats_list = [c1, ] + adapter_feats_list

        # Prompt aggregation
        lvl_pos_emb_prompter = self._get_lvl_pos_embed_prompter(bs, H, W)
        if self.using_clip:
            eos_index = lang_mask.sum(1).long() - 1
            lang_g = lang_feats[torch.arange(bs), eos_index].unsqueeze(1)  # [B, 1, C], [EOS] embeddings
        else:
            lang_g = lang_feats[:, 0].unsqueeze(1)  # [B, 1, C], [CLS] embeddings

        # dense_prompts = lang_g.clone().detach()                                                                       # 251017 modifed
        dense_prompts = lang_g.clone()
        sparse_prompts = self.sparse_prompts.weight.unsqueeze(0).repeat(bs, 1, 1)  # [B, P, C]                        # 251017 modifed expand -> repeat .expand(bs, -1, -1)
        prompt_pos = self.prompt_pos.weight.unsqueeze(0).expand(bs, -1, -1)  # [B, 1+P, C]                              # 251017 modifed

        # sparse_prompts initialize
        prompts = self.lang_proj(prompts)
        sparse_prompts = self.sparse_prompts_initializer(sparse_prompts, prompts, prompt_pos[:, 1:, :])
        sparse_prompts = self.memory_prompts_initializer(
            sparse_prompts,
            memory_pos=memory_pos,
            memory_neg=memory_neg,
            prompt_pos=prompt_pos[:, 1:, :],
        )

        all_prompts = torch.cat([dense_prompts, sparse_prompts], dim=1)

        for i, layer in enumerate(self.prompt_blocks):
            all_prompts = layer(all_prompts, adapter_feats, lang_feats, lang_mask, spatial_shapes=deform_inputs1[1],
                                prompt_pos=prompt_pos, vis_pos=lvl_pos_emb_prompter)

        # ViT neck
        # vit_feats = vit_feats.permute(0, 3, 1, 2)
        # vit_feats = self.vis_model.neck(vit_feats)
        # vit_feats = vit_feats + c3
        vit_feats = vit_feats.reshape(bs, h, w, -1).permute(0, 3, 1, 2)

        return adapter_feats_list, vit_feats, lang_feats, all_prompts
