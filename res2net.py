import res2net50_v1b
import torch.nn as nn
import torch

class Res2Net50FeatureExtractor(nn.Module):
    def __init__(self, device, pretrained=False, **kwargs):
        super(Res2Net50FeatureExtractor, self).__init__()
        self.model = res2net50_v1b.res2net50_v1b(pretrained=pretrained, device=device)
        self.blocks = [self.model.layer1, self.model.layer2, self.model.layer3, self.model.layer4]

    def forward(self, x):
        stage_features = []
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        for block in self.blocks:
            x = block(x)
            stage_features.append(x)

        return stage_features

if __name__ == '__main__':
    d = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"device:{d}")
    images = torch.rand(2, 3, 256, 256).to(d)
    m = Res2Net50FeatureExtractor(pretrained=True, device=d)
    m.eval()
    features_ = m(images)
    print(type(features_))
    for i, f in enumerate(features_):
        print(f"{i}, {f.shape}")