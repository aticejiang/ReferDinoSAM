from nets.ReferdinoSAM_module_new import *
from segment_anything import sam_model_registry, SamPredictor
from transformers import BertModel, BertTokenizer, CLIPTextModel
from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l

# from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
import torch
import argparse


# class nnUNetTrainerReferSAM(nnUNetTrainer):
#     def __init__(
#         self,
#         plans: dict,
#         configuration: str,
#         fold: int,
#         dataset_json: dict,
#         device: torch.device = torch.device("cuda"),
#     ):
#         super().__init__(plans, configuration, fold, dataset_json, device)
#         self.enable_deep_supervision = False


class Referdino_SAM(nn.Module):
    def __init__(self, sam_model, dinotxt_model, args, num_classes=1, criterion=None, **kwargs):
        super(Referdino_SAM, self).__init__()
        self.sam_prompt_encoder = sam_model.prompt_encoder
        self.sam_mask_decoder = sam_model.mask_decoder
        self.sam_image_encoder = sam_model.image_encoder
        self.text_encoder = dinotxt_model.text_model
        # self.vis_dim = sam_model.image_encoder.embed_dim
        self.vis_dim = dinotxt_model.visual_model.backbone.embed_dim
        # self.lang_dim = self.text_encoder.backbone.embed_dim
        self.lang_dim = 1024
        self.decoder_dim = self.sam_mask_decoder.transformer_dim

        self.vl_adapter = ViTAdapter(dinotxt_model.visual_model.backbone, self.vis_dim, lang_dim=self.lang_dim, with_deconv=True,
                                     using_clip=bool(args.clip_path), **kwargs)
        self.mask_embedding = nn.Sequential(nn.Linear(self.decoder_dim, self.decoder_dim),
                                            nn.GELU(),
                                            nn.Linear(self.decoder_dim, self.decoder_dim))
        self.mask_scaling = nn.Conv2d(1, 1, kernel_size=1)
        self.sparse_embedding = nn.Sequential(
            nn.Linear(self.decoder_dim, self.decoder_dim),
            nn.GELU(),
            nn.Linear(self.decoder_dim, self.decoder_dim),
            nn.LayerNorm(self.decoder_dim, eps=1e-6),
        )
        self.sparse_out_embed = nn.Linear(self.decoder_dim, self.vis_dim)
        self.nonlinear_out = nn.Sigmoid()
        self.nonlinear_out_c = nn.Sigmoid()

        self.using_clip = bool(args.clip_path)
        self.num_classes = num_classes
        self.criterion = criterion
        # self.base_lr = args.lr
        nn.init.constant_(self.mask_scaling.weight, 1.)
        nn.init.constant_(self.mask_scaling.bias, 0.)
        self.mask_embedding.apply(self._init_weights)
        self.sparse_embedding.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def params_to_optimize(self):
        # parameters to optimize
        trainable_param_names_sam_vit = [""]
        if self.using_clip:
            trainable_param_names = ["vl_adapter",
                                     "mask_embedding", "mask_scaling", "sparse_embedding",
                                     "mask_downscaling", "sam_mask_decoder"]
        else:
            trainable_param_names = [""]
        names_frozen = list()
        names_learnable = list()
        params_learnable = list()
        for name, m in self.named_parameters():
            if "vis_model" in name:
                if any([x in name for x in trainable_param_names_sam_vit]):
                    m.requires_grad = True
                    names_learnable.append(name)
                    params_learnable.append(m)
                else:
                    m.requires_grad = False
                    names_frozen.append(name)
            elif any([x in name for x in trainable_param_names]):
                m.requires_grad = True
                names_learnable.append(name)
                params_learnable.append(m)
            else:
                m.requires_grad = False
                names_frozen.append(name)

        print('LEARNABLE params: ', names_learnable)
        return params_learnable

    def encode_prompt(self, embedding_size, masks=None, text_embeds=None):
        bs = embedding_size[0]
        spatial_shape = (embedding_size[-2], embedding_size[-1])
        sparse_embeddings = torch.empty(
            (bs, 0, self.sam_prompt_encoder.embed_dim), device=self.sam_prompt_encoder._get_device()
        )

        if text_embeds is not None:
            sparse_embeddings = torch.cat([sparse_embeddings, text_embeds], dim=1)

        if masks is not None:
            dense_embeddings = self.sam_prompt_encoder._embed_masks(masks)
        else:
            dense_embeddings = self.sam_prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                bs, -1, spatial_shape[0], spatial_shape[1]
            )
        dense_pe = self.sam_prompt_encoder.pe_layer(spatial_shape).unsqueeze(0)
        return sparse_embeddings, dense_embeddings, dense_pe

    def forward(self, img, text, l_mask, targets=None, return_probs=False, memory_pos=None, memory_neg=None):
        '''
            Input:
                img       [BxCxHxW]
                text    [BxN_l]
                l_mask  [BxN_l]
        '''
        batch_size = img.shape[0]
        input_shape = img.shape[-2:]

        # Text encoding
        # if self.using_clip:
        #     with torch.no_grad():
        #         l_feats = self.text_encoder(text, l_mask)[0]  # l_feats: [B, N_l, 768]
        # else:
        #     l_feats = self.text_encoder(text, l_mask)[0]  # l_feats: [B, N_l, 768]
        # l_feats = self.text_encoder(text)[:, 1024:]
        l_feats = self.text_encoder.backbone(text)
        l_feats = self.text_encoder.head(l_feats)[:, :, 1024:]

        # VL pixel decoder
        adapter_feats_list, vit_feats, l_feats, all_prompts = self.vl_adapter(
            img,
            l_feats,
            l_mask,
            memory_pos=memory_pos,
            memory_neg=memory_neg,
        )  # vit_feats:[B, C, H/16, W/16]

        mask_feature = adapter_feats_list[0]  # [B, C, H, W]
        dense_prompts = all_prompts[:, :1]  # [B, 1, C]
        sparse_prompts = all_prompts[:, 1:]  # [B, P, C]

        dense_prompts = self.mask_embedding(dense_prompts)
        coarse_masks = torch.einsum('bqc,bchw->bqhw', dense_prompts, mask_feature)  # [B, 1, H, W]
        mask_prompt = self.mask_scaling(coarse_masks)

        sparse_out_features = self.sparse_out_embed(sparse_prompts)
        sparse_prompts = self.sparse_embedding(sparse_prompts)
        # sparse_embeddings, dense_embeddings, dense_pe = self.encode_prompt(vit_feats.shape, masks=mask_prompt,
        #                                                                    text_embeds=sparse_prompts)
        sparse_embeddings, dense_embeddings, dense_pe = self.encode_prompt([batch_size, self.decoder_dim, input_shape[0]//16, input_shape[1]//16],
                                                                           masks=mask_prompt,
                                                                           text_embeds=sparse_prompts)

        low_res_masks, iou_predictions = self.sam_mask_decoder(
            image_embeddings=self.sam_image_encoder(img),
            image_pe=dense_pe,
            sparse_prompt_embeddings=sparse_embeddings.to(dense_embeddings.dtype),
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )

        low_res_masks = low_res_masks.float()
        coarse_masks = coarse_masks.float()

        masks = F.interpolate(low_res_masks, size=input_shape, mode='bilinear', align_corners=True)
        # pred_masks = masks.squeeze(1)  # [B, H, W]
        pred_masks = masks
        pred_masks = self.nonlinear_out(pred_masks)
        # coarse_masks = coarse_masks.squeeze(1)  # [B, H, W]
        coarse_masks = self.nonlinear_out_c(coarse_masks)

        # if self.training:
        #     if self.criterion is not None:
        #         losses = self.criterion(pred_masks, targets, coarse_masks)
        #         return losses
        #
        # if not return_probs:
        #     pred_masks = pred_masks.sigmoid()
        #     pred_masks = (pred_masks >= 0.5).long()
        return pred_masks, coarse_masks, sparse_out_features

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", type=str, default="workdir", help="work dir")
    parser.add_argument("--run_name", type=str, default="sammed", help="run model name")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--image_size", type=int, default=256, help="image_size")
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument("--data_path", type=str, default="data_demo", help="train data path")
    parser.add_argument("--metrics", nargs='+', default=['iou', 'dice'], help="metrics")
    parser.add_argument("--model_type", type=str, default="vit_l", help="sam model_type")
    parser.add_argument("--sam_checkpoint", type=str, default="/hy-tmp/sam_vit_l_0b3195.pth", help="sam checkpoint")
    parser.add_argument("--boxes_prompt", type=bool, default=True, help="use boxes prompt")
    parser.add_argument("--point_num", type=int, default=1, help="point num")
    parser.add_argument("--iter_point", type=int, default=1, help="iter num")
    parser.add_argument("--multimask", type=bool, default=True, help="ouput multimask")
    parser.add_argument("--encoder_adapter", type=bool, default=False, help="use adapter")
    parser.add_argument("--prompt_path", type=str, default=None, help="fix prompt path")
    parser.add_argument("--save_pred", type=bool, default=False, help="save result")
    parser.add_argument("--clip_path", type=str, default=None, help="clip_text_path")
    parser.add_argument("--precision", type=str, default=None, help="default float32, can be bf16 fp16")
    parser.add_argument("--ck_bert", type=str, default='bert-base-uncased', help="bert type")
    args = parser.parse_args()
    if args.iter_point > 1:
        args.point_num = 1
    return args


def ReferdinoSAM_builder():
    args = parse_args()

    # torch_dtype = torch.float32
    # if args.precision == "bf16":
    #     torch_dtype = torch.bfloat16
    # elif args.precision == "fp16":
    #     torch_dtype = torch.half
    #
    # if args.clip_path:
    #     text_model = CLIPTextModel.from_pretrained(args.clip_path, torch_dtype=torch_dtype)
    # else:
    #     text_model = BertModel.from_pretrained(args.ck_bert, torch_dtype=torch_dtype)
    #     text_tokenizer = BertTokenizer.from_pretrained(args.ck_bert, torch_dtype=torch_dtype)
    text_model = BertModel.from_pretrained(args.ck_bert)

    sam_model = sam_model_registry[args.model_type](args).to(args.device)

    dinotxt_model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
        weights='/hy-tmp/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth',
        backbone_weights='/hy-tmp/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')

    sam_configs = {
        "vit_h": {"interaction_indexes": [[0, 7], [8, 15], [16, 23], [24, 31]], "num_heads": 16, "vl_dim": 1280},
        "vit_l": {"interaction_indexes": [[0, 5], [6, 11], [12, 17], [18, 23]], "num_heads": 16, "vl_dim": 1024},
        "vit_b": {"interaction_indexes": [[0, 2], [3, 5], [6, 8], [9, 11]], "num_heads": 12, "vl_dim": 768},
    }

    adapter_configs = {
        'drop_path_rate': 0.0,
        'dropout': 0.0,
        'conv_inplane': 64,
        'n_points': 4,
        'deform_num_heads': sam_configs[args.model_type]["num_heads"],
        'deform_ratio': 0.5,
        'cffn_ratio': 2.0,
        'add_vit_feature': False,
        'interaction_indexes': sam_configs[args.model_type]["interaction_indexes"],
        'with_cp': False,
        'init_values': 1e-6,
        'vl_dim': sam_configs[args.model_type]["vl_dim"],
        'num_prompts': [16, 4],
        'num_extra_layers': 2,
        "num_prompt_layers": 2,
    }

    for name, param in sam_model.image_encoder.named_parameters():
        param.requires_grad = False
    for name, param in text_model.named_parameters():
        param.requires_grad = False
    for name, param in dinotxt_model.named_parameters():
        param.requires_grad = False
    # for name, param in tokenizer.named_parameters():
    #     param.requires_grad = False

    model = Referdino_SAM(sam_model, dinotxt_model, args, criterion=None, **adapter_configs)

    return model



if __name__=="__main__":
    model = ReferdinoSAM_builder()

    text_model = BertModel.from_pretrained('bert-base-uncased')
    text_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    dinotxt_model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
        backbone_weights='D:/Labs/dinov3/pretrain_model/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')

    img = torch.randn(1, 3, 256, 256).to('cpu')
    text = "This is a positive example, i do not know what is this."
    inputs_t = text_tokenizer(text, padding='max_length', max_length=77, return_tensors="pt")
    text_embed = text_model(**inputs_t).last_hidden_state
    tokenized_texts_tensor = tokenizer.tokenize(text)
    # text_features = dinotxt_model.text_model.backbone(tokenized_texts_tensor)
    preds, output_features = model(img, tokenized_texts_tensor, inputs_t['attention_mask'])

    # model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(backbone_weights='D:/Labs/dinov3/pretrain_model/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
    #
    # import urllib
    # from PIL import Image
    # import matplotlib.pyplot as plt
    #
    #
    # def load_image_from_url(url: str) -> Image:
    #     with urllib.request.urlopen(url) as f:
    #         return Image.open(f).convert("RGB")
    #
    #
    # EXAMPLE_IMAGE_URL = "https://dl.fbaipublicfiles.com/dinov2/images/example.jpg"
    # img_pil = load_image_from_url(EXAMPLE_IMAGE_URL)
    # plt.imshow(img_pil)
    #
    # import torch
    # from dinov3.data.transforms import make_classification_eval_transform
    #
    # image_preprocess = make_classification_eval_transform()
    # image_tensor = torch.stack([image_preprocess(img_pil)], dim=0).cuda()
    #
    # texts = ["photo of dogs", "photo of a chair", "photo of a bowl", "photo of a tupperware"]
    # class_names = ["dog", "chair", "bowl", "tupperware"]
    # tokenized_texts_tensor = tokenizer.tokenize(texts).cuda()
    # model = model.cuda()
    # with torch.autocast('cuda', dtype=torch.float):
    #     with torch.no_grad():
    #         image_features = model.encode_image(image_tensor)
    #         text_features = model.encode_text(tokenized_texts_tensor)
    #
    # MODEL_TO_NUM_LAYERS = {
    #     "dinov3_vits16": 12,
    #     "dinov3_vits16plus": 12,
    #     "dinov3_vitb16": 12,
    #     "dinov3_vitl16": 24,
    #     "dinov3_vith16plus": 32,
    #     "dinov3_vit7b16": 40,
    # }
    #
    # n_layers = MODEL_TO_NUM_LAYERS['dinov3_vitl16']
    #
    # with torch.inference_mode():
    #     with torch.autocast(device_type='cuda', dtype=torch.float32):
    #         feats = model.visual_model.backbone.get_intermediate_layers(image_tensor, n=range(n_layers),
    #                                               reshape=True, norm=True)

    print('done')
