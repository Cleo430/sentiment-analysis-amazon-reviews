# -*- coding: utf-8 -*-
import pandas as pd # 导入pandas库，用于数据处理和分析
import matplotlib.pyplot as plt # 导入matplotlib库，用于数据可视化
import re # 导入正则表达式库

# 设置matplotlib以支持中文显示，避免乱码
plt.rcParams['font.family'] = 'Microsoft YaHei' # 设置字体为微软雅黑，适用于Windows中文系统
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示为方块的问题

# 日志文件设置
log_file = open("D:\\AI project\\data wash\\error_pattern_log.txt", "w", encoding="utf-8") # 打开日志文件
def log_print(message):
    print(message) # 在终端打印，方便调试
    log_file.write(message + "\n") # 将信息写入日志文件
    log_file.flush() # 立即刷新缓冲区到磁盘

log_print("日志文件已打开。")

# 定义文件路径
error_samples_path = r'D:\AI project\data wash\error_samples.csv' # 错误样本CSV文件路径
output_image_path = r'D:\AI project\data wash\error_pattern.png' # 输出饼图路径

try:
    log_print("开始执行错误模式分析脚本...")

    # 1. 加载 error_samples.csv 数据
    df_errors = pd.read_csv(error_samples_path) # 读取错误样本数据
    log_print(f"成功加载错误样本数据，共 {len(df_errors)} 条评论。")

    # 初始化分析结果字典
    analysis_results = {
        '短评论 (少于20词)': 0,
        '长评论 (超过100词)': 0,
        '包含否定词': 0,
        '讽刺模式1 (正面词+转折词)': 0,
        '讽刺模式2 (感叹词+负面内容)': 0,
        '讽刺模式3 (夸张正面词描述负面结果)': 0,
        '讽刺模式4 (条件句)': 0,
        '混合情感评论': 0,
        '其他': 0 # 用于收集不符合上述任何模式的评论
    }

    # 定义否定词、正面词、负面词
    negation_words = ["not", "never", "no", "wasn't", "isn't", "don't", "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't", "shouldn't", "haven't", "hasn't", "hadn't"] # 常用否定词列表
    positive_words = ['love', 'great', 'good', 'excellent', 'amazing', 'fantastic', 'wonderful', 'perfect'] # 常用正面词列表
    negative_words = ['bad', 'terrible', 'worst', 'horrible', 'poor', 'disappointing', 'awful'] # 常用负面词列表
    
    # 转换为小写，方便匹配
    negation_words = [word.lower() for word in negation_words]
    positive_words = [word.lower() for word in positive_words]
    negative_words = [word.lower() for word in negative_words]

    # 遍历每条评论进行分析
    for index, row in df_errors.iterrows():
        text = str(row['Text']).lower() # 将评论文本转换为小写
        words = text.split() # 按空格分割单词
        word_count = len(words) # 计算词数
        
        # 标记是否已分类，避免重复计数
        classified = False

        # 1. 统计词数
        if word_count < 20:
            analysis_results['短评论 (少于20词)'] += 1
            classified = True
        elif word_count > 100:
            analysis_results['长评论 (超过100词)'] += 1
            classified = True

        # 2. 检测包含否定词的评论
        if any(neg_word in text for neg_word in negation_words):
            analysis_results['包含否定词'] += 1
            classified = True

        # 3. 检测讽刺语气评论
        # 模式1：正面词+转折词 (great... but, love it... except, perfect... until)
        if re.search(r'(?:great|love it|perfect).*(?:but|except|until)', text):
            analysis_results['讽刺模式1 (正面词+转折词)'] += 1
            classified = True
        # 模式2：感叹词+负面内容 (Oh wonderful, it broke immediately)
        if re.search(r'(?:oh wonderful|just what i needed).*(?:broke|defective|stopped working)', text):
            analysis_results['讽刺模式2 (感叹词+负面内容)'] += 1
            classified = True
        # 模式3：夸张正面词描述负面结果 (Absolutely amazing how fast it stopped working)
        if re.search(r'(?:absolutely amazing|fantastic|excellent).*(?:stopped working|broken|failed)', text):
            analysis_results['讽刺模式3 (夸张正面词描述负面结果)'] += 1
            classified = True
        # 模式4：条件句 (Would be great if it actually worked, Nice product... if you like wasting money)
        if re.search(r'(?:would be great if|nice product if).*(?:worked|wasting money)', text):
            analysis_results['讽刺模式4 (条件句)'] += 1
            classified = True

        # 4. 检测混合情感评论（同时出现正面词和负面词）
        has_positive = any(p_word in text for p_word in positive_words) # 检查是否包含正面词
        has_negative = any(n_word in text for n_word in negative_words) # 检查是否包含负面词
        if has_positive and has_negative:
            analysis_results['混合情感评论'] += 1
            classified = True
            
        if not classified:
            analysis_results['其他'] += 1

    log_print("评论分析完成。")

    # 5. 把以上分类结果画成饼图
    labels = []
    sizes = []
    # 过滤掉数量为0的类别，避免饼图中出现过多细小切片
    for key, value in analysis_results.items():
        if value > 0:
            labels.append(f'{key} ({value})') # 标签包含数量
            sizes.append(value)

    if not sizes:
        log_print("没有足够的分析结果来绘制饼图。")
    else:
        plt.figure(figsize=(10, 8)) # 创建图表
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140) # 绘制饼图
        plt.axis('equal') # 使饼图为圆形
        plt.title('错误预测评论模式分布', fontsize=16) # 设置标题
        plt.tight_layout() # 调整布局
        plt.savefig(output_image_path) # 保存饼图
        log_print(f"错误模式饼图已保存到：{output_image_path}")

    # 6. 把分析结果输出到 error_pattern_log.txt
    log_print("\n--- 错误预测评论模式分析结果 ---")
    for pattern, count in analysis_results.items():
        log_print(f"{pattern}: {count} 条")

finally:
    log_print("错误模式分析脚本执行完毕。")
    log_file.close() # 确保日志文件被关闭
