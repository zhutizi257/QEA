import matplotlib.pyplot as plt
import re
import os
import glob

def read_ppl_data(file_path):
    """
    读取单个txt文件中的PPL数据
    返回: (steps, ppls) 两个列表
    """
    steps = []
    ppls = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # 使用正则表达式匹配 "Step xxx, PPL: xxx" 格式
        pattern = r'Step\s+(\d+),\s+PPL:\s+([\d.]+)'
        matches = re.findall(pattern, content)
        
        for step, ppl in matches:
            steps.append(int(step))
            ppls.append(float(ppl))
            
    except Exception as e:
        print(f"读取文件 {file_path} 时出错: {e}")
        
    return steps, ppls

def plot_ppl_comparison(file_paths, output_path=None):
    """
    画PPL对比折线图
    """
    plt.figure(figsize=(12, 8))
    
    # 设置中文字体（根据系统选择合适的字体）
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    for i, file_path in enumerate(file_paths):
        steps, ppls = read_ppl_data(file_path)
        
        if steps and ppls:
            # 获取文件名作为标签
            file_name = os.path.basename(file_path).replace('.txt', '')
            
            plt.plot(steps, ppls, 
                    marker='o', 
                    linewidth=2, 
                    markersize=6,
                    color=colors[i % len(colors)],
                    label=file_name)
            
            print(f"已绘制 {file_name}: {len(steps)} 个数据点")
        else:
            print(f"文件 {file_path} 没有找到有效数据")
    
    # 设置图表属性
    plt.xlabel('Training Steps', fontsize=12)
    plt.ylabel('Perplexity (PPL)', fontsize=12)
    plt.title('PPL Comparison Across Different Experiments', fontsize=14, fontweight='bold')
    
    # 添加网格
    plt.grid(True, alpha=0.3)
    
    # 添加图例
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存或显示图片
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存到: {output_path}")
    
    plt.show()

# 使用方法1: 手动指定文件列表
def main_manual():
    """手动指定文件路径"""
    file_paths = [
        '/home/zhangchenhao/project/dfq_fine_tuning/ppl/ppl_extract1.txt',
        '/home/zhangchenhao/project/dfq_fine_tuning/ppl/ppl_extract2.txt', 
    ]
    
    # 过滤存在的文件
    existing_files = [f for f in file_paths if os.path.exists(f)]
    
    if existing_files:
        plot_ppl_comparison(existing_files, '/home/zhangchenhao/project/dfq_fine_tuning/ppl/ppl_comparison.png')
    else:
        print("没有找到指定的文件！")

# 使用方法2: 自动读取当前目录下所有txt文件
def main_auto():
    """自动读取当前目录下所有txt文件"""
    # 获取当前目录下所有txt文件
    file_paths = glob.glob('*.txt')
    
    if file_paths:
        print(f"找到 {len(file_paths)} 个txt文件:")
        for f in file_paths:
            print(f"  - {f}")
        
        plot_ppl_comparison(file_paths, 'ppl_comparison.png')
    else:
        print("当前目录下没有找到txt文件！")

# 使用方法3: 交互式选择文件
def main_interactive():
    """交互式选择文件"""
    print("当前目录下的txt文件:")
    txt_files = glob.glob('*.txt')
    
    if not txt_files:
        print("没有找到txt文件！")
        return
    
    for i, file in enumerate(txt_files):
        print(f"{i+1}. {file}")
    
    print("\n请选择要对比的文件（输入文件编号，用空格分隔，如: 1 2 3）:")
    selection = input().strip().split()
    
    try:
        selected_files = [txt_files[int(i)-1] for i in selection]
        plot_ppl_comparison(selected_files, 'ppl_comparison.png')
    except (ValueError, IndexError):
        print("输入格式错误！")

if __name__ == "__main__":
    # 选择一种使用方法：
    
    # 方法1: 手动指定文件
    main_manual()
    
    # 方法2: 自动读取所有txt文件
    # main_auto()
    
    # 方法3: 交互式选择
    # main_interactive()