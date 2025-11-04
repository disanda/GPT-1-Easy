import os
from charset_normalizer import from_path

def convert_to_utf8(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for filename in os.listdir(input_dir):
        if filename.endswith('.txt'):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            try:
                # 自动识别编码并读取
                result = from_path(input_path).best()
                if result is None:
                    print(f"[跳过] 无法识别编码: {filename}")
                    continue

                # 保存为 UTF-8 编码
                with open(output_path, 'w', encoding='utf-8') as f_out:
                    f_out.write(str(result))
                print(f"[完成] {filename} -> {result.encoding} -> UTF-8")

            except Exception as e:
                print(f"[错误] {filename}: {e}")

convert_to_utf8('./raw_data_txt', './utf8_converted')