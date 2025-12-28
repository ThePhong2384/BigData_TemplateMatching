import os

def create_hadoop_input(image_folder, output_file):
    print(f"--- Đang tạo danh sách đường dẫn từ: {image_folder} ---")
    count = 0
    # Lấy đường dẫn tuyệt đối để Mapper dù đứng ở đâu cũng mở được ảnh
    abs_folder = os.path.abspath(image_folder)
    
    with open(output_file, "w", encoding="utf-8") as f:
        for filename in os.listdir(abs_folder):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(abs_folder, filename)
                # Chỉ ghi đường dẫn, KHÔNG ghi nội dung ảnh
                f.write(f"{img_path}\n")
                count += 1
    
    print(f"--- HOÀN THÀNH ---")
    print(f"Đã tạo file {output_file} với {count} đường dẫn ảnh.")

if __name__ == "__main__":
    create_hadoop_input("query_images", "input_data.txt")