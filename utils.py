import torch
import torch.nn.functional as F

class ContrastiveLoss(torch.nn.Module):
    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        # İki çıktı arasındaki Öklid Mesafesini (Euclidean Distance) ölç
        euclidean_distance = F.pairwise_distance(output1, output2)
        
        # FORMÜL (Yann LeCun abimizin formülü):
        # Label 0 (Aynı) ise: Mesafe^2
        # Label 1 (Farklı) ise: Max(0, Margin - Mesafe)^2
        loss_contrastive = torch.mean((1-label) * torch.pow(euclidean_distance, 2) +
                                      (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))
        
        return loss_contrastive