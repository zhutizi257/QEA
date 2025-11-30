import re
import os

def extract_ppl_lines(input_file, output_file):
    """
    从训练日志中提取包含PPL信息的行
    """
    ppl_lines = []
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                # 查找包含 "PPL:" 的行
                if "PPL:" in line:
                    # 使用正则表达式提取 Step 和 PPL 信息
                    match = re.search(r'Step (\d+), PPL: ([\d.]+)', line)
                    if match:
                        step = match.group(1)
                        ppl = match.group(2)
                        ppl_lines.append(f"Step {step}, PPL: {ppl}")
    
        # 写入新文件
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("# PPL 提取结果\n")
            f.write("# 格式: Step <步数>, PPL: <困惑度值>\n")
            f.write("=" * 50 + "\n\n")
            
            for line in ppl_lines:
                f.write(line + "\n")
        
        print(f"成功提取 {len(ppl_lines)} 条 PPL 记录")
        print(f"结果已保存到: {output_file}")
        
        # 打印前几条记录作为预览
        if ppl_lines:
            print("\n前几条记录:")
            for line in ppl_lines[:5]:
                print(f"  {line}")
            if len(ppl_lines) > 5:
                print(f"  ... 还有 {len(ppl_lines) - 5} 条记录")
                
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
    except Exception as e:
        print(f"处理文件时出错: {e}")

def main():
    # 输入文件路径
    input_file = "/home/zhangchenhao/project/dfq_fine_tuning/ppl/llama-6qubit-5000.log"
    
    # 生成输出文件路径（在同一目录下）
    input_dir = os.path.dirname(input_file)
    output_file = os.path.join(input_dir, "ppl_extract.txt")
    
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print("-" * 50)
    
    # 提取PPL信息
    extract_ppl_lines(input_file, output_file)

if __name__ == "__main__":
    main()
