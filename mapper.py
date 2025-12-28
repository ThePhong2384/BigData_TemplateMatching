import sys
import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from segment_anything import sam_model_registry

class HadoopMapperTM:
    def __init__(self):
        self.device = torch.device('cpu')
        try:
            sam = sam_model_registry["vit_b"]().to(self.device)
            sam.load_state_dict(torch.load(r"C:\Templatematching\sam_hq_vit_b.pth", map_location='cpu'), strict=False)
            self.encoder = sam.image_encoder.eval()
            
            # Nạp Template
            T_raw = torch.load(r"C:\Templatematching\template.pt", map_location='cpu', weights_only=False)
            
            with torch.no_grad():
                # Zero-mean và L2 Normalize cho Template
                T_mean = T_raw.mean(dim=1, keepdim=True)
                self.T_norm = F.normalize(T_raw - T_mean, p=2, dim=1)
            
            _, _, self.th, self.tw = self.T_norm.shape
            self.template_area = float(self.th * self.tw)
            
            # Hệ số làm sắc nét (Càng cao càng phân biệt mạnh)
            self.sharpen_pow = 8 
            
        except Exception as e:
            sys.stderr.write(f"reporter:status:ERROR_INIT: {str(e)}\n")
            sys.exit(1)

    def process_image(self, path):
        try:
            if not os.path.exists(path): return 0.0
            
            img = Image.open(path).convert("RGB")
            t = torch.as_tensor(np.array(img.resize((1024, 1024)))).permute(2, 0, 1).unsqueeze(0).float()
            
            with torch.no_grad():
                # 1. Trích xuất đặc trưng và chuẩn hóa ZNCC
                f_raw = self.encoder(t)
                f_mean = f_raw.mean(dim=1, keepdim=True)
                f_norm = F.normalize(f_raw - f_mean, p=2, dim=1)

                # 2. Tương quan chéo
                heatmap = F.conv2d(f_norm, self.T_norm)

                # 3. Lấy giá trị Max và đưa về [0, 1]
                max_val = torch.max(heatmap).item()
                raw_score = max_val / self.template_area
                
                # Kẹp giá trị trong khoảng [0, 1] trước khi làm sắc nét
                raw_score = max(0.0, min(1.0, float(raw_score)))

                # 4. CẢI TIẾN: LÀM SẮC NÉT (SHARPENING)
                # Hàm lũy thừa giúp kéo các giá trị thấp xuống rất sâu, 
                # chỉ những giá trị cực cao mới được giữ lại ở mức > 0.8
                sharpened_score = raw_score ** self.sharpen_pow
                
                return sharpened_score

        except Exception as e:
            sys.stderr.write(f"reporter:status:ERROR_PROCESS: {os.path.basename(path)} - {str(e)}\n")
            return 0.0

    def run(self):
        for line in sys.stdin:
            img_path = line.strip()
            if not img_path: continue
            score = self.process_image(img_path)
            print(f"{os.path.basename(img_path)}\t{score}")

if __name__ == "__main__":
    mapper = HadoopMapperTM()
    mapper.run()