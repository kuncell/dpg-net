import res2net
import msdeformableAtten
import forgery_aware
import loss as Loss
import torch
import torch.nn as nn
# import config as Cfg
import torchvision.transforms as transforms
Device = "cuda:0" if torch.cuda.is_available() else "cpu"
def create_logits_head(in_channel, up = 2):
    return nn.Sequential(
        nn.Conv2d(in_channel, 64, 3, padding=1, bias=False),
        nn.GELU(),
        nn.Conv2d(64, up*up, kernel_size=1, bias=False),
        nn.PixelShuffle(up),
    )

class Model(nn.Module):
    def __init__(self,):
        super(Model, self).__init__()
        self.resnet = res2net.Res2Net50FeatureExtractor(pretrained=True, device=Device)
        self.atten = msdeformableAtten.GCCM(in_channels = [2048, 1024, 512, 256],
                                            device=Device)
        # 降低 res2net 最后输出的维度
        self.conv1 = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True)
        )
        self.forgery_aware1 = forgery_aware.PGGM(in_c1=256, in_c2=256, gate_gn_group=32, multiple=2, attention_r=1)
        self.forgery_aware2 = forgery_aware.PGGM(in_c1=256, in_c2=256, gate_gn_group=32, multiple=2, attention_r = 1)
        self.forgery_aware3 = forgery_aware.PGGM(in_c1=256, in_c2=256, gate_gn_group=32, multiple=2, attention_r = 2)
        self.get_logits= create_logits_head(256, 4)

    def forward(self, x):
        features_ = self.resnet(x)
        # res2net 输出的最后特征
        last_feature = features_[-1]
        # 将特征翻转，小分辨率在前面
        features_ = features_[::-1]
        # msdeformable 输出的特征
        atten_feats = self.atten(features_)
        # 翻转回来
        atten_feats = atten_feats[::-1]
        # 调整res2net 输出的通道
        last_feature = self.conv1(last_feature)
        # res2net 输出的特征 和 msdeformable 最后的输出进行相加
        last_feature = last_feature + atten_feats[-1]
        forgery_aware1_feats = self.forgery_aware1(last_feature, atten_feats[-2])
        forgery_aware2_feats = self.forgery_aware2(forgery_aware1_feats, atten_feats[-3])
        forgery_aware3_feats = self.forgery_aware3(forgery_aware2_feats, atten_feats[-4])
        logit = self.get_logits(forgery_aware3_feats)
        return [logit]


if __name__ == '__main__':
    model = Model()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    images = torch.rand(1, 3, 256, 256).to(device)
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    images = normalize(images)
    gt = torch.rand(1, 1, 256, 256).to(device)
    outputs = model(images)
    if type(outputs) is list:
        print(f"{[i.shape for i in outputs]}")
    else:
        print(f"output shape {outputs.shape}")

    loss = Loss.deep_supervision_loss(outputs, gt, output_weights=tuple([1.0]))
    mask = [torch.sigmoid(o) for o in outputs]
    for m in mask:
        print(f"mask shape {m.shape}, min {m.min()}, max {m.max()}")
    print(loss)