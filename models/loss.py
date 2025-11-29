import torch
import torch.nn as nn
import torch.nn.functional as F

class SiamLoss(nn.Module):
    def __init__(self):
        super(SiamLoss, self).__init__()

    def focal_loss(self, pred, gt):
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()

        neg_weights = torch.pow(1 - gt, 4)

        loss = 0
        pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
        neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

        num_pos = pos_inds.float().sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum()

        if num_pos == 0:
            loss = -neg_loss
        else:
            loss = -(pos_loss + neg_loss) / num_pos
        return loss

    def forward(self, outputs, targets):
        hm_pred, wh_pred, offset_pred = outputs
        hm_gt, wh_gt, offset_gt, mask = targets
        
        hm_loss = self.focal_loss(hm_pred, hm_gt)
        
        mask = mask.expand_as(wh_pred)
        wh_loss = F.l1_loss(wh_pred * mask, wh_gt * mask, reduction='sum') / (mask.sum() + 1e-4)
        
        off_loss = F.l1_loss(offset_pred * mask, offset_gt * mask, reduction='sum') / (mask.sum() + 1e-4)
        
        total_loss = hm_loss + 0.1 * wh_loss + 1.0 * off_loss
        
        return total_loss, {"hm_loss": hm_loss, "wh_loss": wh_loss, "off_loss": off_loss}
