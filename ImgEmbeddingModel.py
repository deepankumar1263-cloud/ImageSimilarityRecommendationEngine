import torch
import torch.nn as nn
import torchvision.models as models

def get_resnet50_embedder():
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    modules = list(resnet.children())[:-1]
    model = nn.Sequential(*modules)
    
    model.eval()
    return model
