class MultiTaskLoss(nn.Module):
    def __init__(self,
                 lambda_seg=1,
                 lambda_wp=1):
        super().__init__()
        self.lambda_seg=lambda_seg
        self.lambda_wp=lambda_wp
        self.bce=nn.CrossEntropyLoss()
        self.mse=nn.MSELoss()

    def forward(self,
                pred_seg,
                gt_seg,
                pred_wp,
                gt_wp):
        loss_seg=self.bce(pred_seg,gt_seg)
        loss_wp=self.mse(pred_wp,gt_wp)
        total=self.lambda_seg*loss_seg+self.lambda_wp*loss_wp
        return total