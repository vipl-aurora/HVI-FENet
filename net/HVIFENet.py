import torch
import torch.nn as nn
from net.HVI_transform import RGB_HVI
from net.transformer_utils import *
from net.LCA import *
from huggingface_hub import PyTorchModelHubMixin
from net.IGFE import IGFE
from net.MSE import MSE
class HVIFENet(nn.Module, PyTorchModelHubMixin):
    def __init__(self, 
                 channels=[36, 36, 72, 144],
                 heads=[1, 2, 4, 8],
                 norm=False,
                 use_igfe=True,
                 use_illumination_guidance=True,
                 use_mse=True
        ):
        super().__init__()
        
        
        [ch1, ch2, ch3, ch4] = channels
        [head1, head2, head3, head4] = heads
        self.use_igfe = use_igfe
        self.use_illumination_guidance = use_illumination_guidance
        self.use_mse = use_mse
        
        # HV_ways
        self.HVE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(3, ch1, 3, stride=1, padding=0,bias=False)
            )
        self.HVE_block1 = NormDownsample(ch1, ch2, use_norm = norm)
        self.HVE_block2 = NormDownsample(ch2, ch3, use_norm = norm)
        self.HVE_block3 = NormDownsample(ch3, ch4, use_norm = norm)
        
        self.HVD_block3 = NormUpsample(ch4, ch3, use_norm = norm)
        self.HVD_block2 = NormUpsample(ch3, ch2, use_norm = norm)
        self.HVD_block1 = NormUpsample(ch2, ch1, use_norm = norm)
        self.HVD_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 2, 3, stride=1, padding=0,bias=False)
        )
        if use_igfe:
            self.igfe1 = IGFE(ch2, use_illumination_guidance=use_illumination_guidance)
            self.igfe2 = IGFE(ch3, use_illumination_guidance=use_illumination_guidance)
        if use_mse:
            self.mse4 = MSE(ch4)
            self.mse5 = MSE(ch3)


        
        
        # I_ways
        self.IE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(1, ch1, 3, stride=1, padding=0,bias=False),
            )
        self.IE_block1 = NormDownsample(ch1, ch2, use_norm = norm)
        self.IE_block2 = NormDownsample(ch2, ch3, use_norm = norm)
        self.IE_block3 = NormDownsample(ch3, ch4, use_norm = norm)
        
        self.ID_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.ID_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.ID_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.ID_block0 =  nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 1, 3, stride=1, padding=0,bias=False),
            )
        
        self.HV_LCA1 = HV_LCA(ch2, head2)
        self.HV_LCA2 = HV_LCA(ch3, head3)
        self.HV_LCA3 = HV_LCA(ch4, head4)
        self.HV_LCA4 = HV_LCA(ch4, head4)
        self.HV_LCA5 = HV_LCA(ch3, head3)
        self.HV_LCA6 = HV_LCA(ch2, head2)
        
        self.I_LCA1 = I_LCA(ch2, head2)
        self.I_LCA2 = I_LCA(ch3, head3)
        self.I_LCA3 = I_LCA(ch4, head4)
        self.I_LCA4 = I_LCA(ch4, head4)
        self.I_LCA5 = I_LCA(ch3, head3)
        self.I_LCA6 = I_LCA(ch2, head2)
        
        self.trans = RGB_HVI()

    def forward(self, x):
        dtype = x.dtype

        # ================= RGB → HVI =================
        hvi = self.trans.HVIT(x)
        i = hvi[:, 2:3, :, :].to(dtype)  # I channel (1, H, W)

        # ================= Encoder =================
        # ---- stage 0
        i_enc0 = self.IE_block0(i)
        hv_0 = self.HVE_block0(hvi)

        i_jump0 = i_enc0
        hv_jump0 = hv_0

        # ---- stage 1
        i_enc1 = self.IE_block1(i_enc0)
        hv_1 = self.HVE_block1(hv_0)

        i_enc2 = self.I_LCA1(i_enc1, hv_1)

        hv_2 = self.HV_LCA1(hv_1, i_enc1)
        if self.use_igfe:
            hv_2 = self.igfe1(hv_2, i_enc2 if self.use_illumination_guidance else None,
                              self.use_illumination_guidance)

        v_jump1 = i_enc2
        hv_jump1 = hv_2

        # ---- stage 2
        i_enc2_d = self.IE_block2(i_enc2)
        hv_2_d = self.HVE_block2(hv_2)

        i_enc3 = self.I_LCA2(i_enc2_d, hv_2_d)

        hv_3 = self.HV_LCA2(hv_2_d, i_enc2_d)
        if self.use_igfe:
            hv_3 = self.igfe2(hv_3, i_enc3 if self.use_illumination_guidance else None,
                              self.use_illumination_guidance)

        v_jump2 = i_enc3
        hv_jump2 = hv_3

        # ---- stage 3（不再用 SNR，进入语义层）
        i_enc3_d = self.IE_block3(i_enc3)
        hv_3_d = self.HVE_block3(hv_3)

        i_enc4 = self.I_LCA3(i_enc3_d, hv_3_d)
        hv_4 = self.HV_LCA3(hv_3_d, i_enc3_d)

        # ================= Decoder =================
        # ---- stage 4
        i_dec4 = self.I_LCA4(i_enc4, hv_4)

        hv_4 = self.HV_LCA4(hv_4, i_enc4)
        if self.use_mse:
            hv_4 = self.mse4(hv_4)

        # ---- stage 3
        hv_3 = self.HVD_block3(hv_4, hv_jump2)
        i_dec3 = self.ID_block3(i_dec4, v_jump2)

        i_dec2 = self.I_LCA5(i_dec3, hv_3)

        hv_2 = self.HV_LCA5(hv_3, i_dec3)
        if self.use_mse:
            hv_2 = self.mse5(hv_2)

        # ---- stage 2
        hv_2 = self.HVD_block2(hv_2, hv_jump1)
        i_dec2 = self.ID_block2(i_dec2, v_jump1)

        i_dec1 = self.I_LCA6(i_dec2, hv_2)

        hv_1 = self.HV_LCA6(hv_2, i_dec2)

        # ---- stage 1
        i_dec1 = self.ID_block1(i_dec1, i_jump0)
        i_dec0 = self.ID_block0(i_dec1)

        hv_1 = self.HVD_block1(hv_1, hv_jump0)
        hv_0 = self.HVD_block0(hv_1)

        # ================= HVI → RGB =================
        output_hvi = torch.cat([hv_0, i_dec0], dim=1) + hvi
        output_rgb = self.trans.PHVIT(output_hvi)

        return output_rgb

    def HVIT(self,x):
        hvi = self.trans.HVIT(x)
        return hvi

    
    

