import torch
import torch.nn as nn
import torchvision.models as models

class SharedBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])

    def forward(self, x):
        return self.encoder(x)
        
class BoundaryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(512,256,3,padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256,128,3,padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128,2,1)
        )

    def forward(self,x):
        return self.decoder(x)
        
class WaypointHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512,256),
            nn.ReLU(),
            nn.Linear(256,128),
            nn.ReLU(),
            nn.Linear(128,6)
        )

    def forward(self,x):
        x=self.pool(x)
        return self.regressor(x)
        
class AgriBoundaryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SharedBackbone()
        self.segmentation = BoundaryHead()
        self.waypoints = WaypointHead()

    def forward(self,x):
        f=self.backbone(x)
        seg=self.segmentation(f)
        wp=self.waypoints(f)
        return seg,wp