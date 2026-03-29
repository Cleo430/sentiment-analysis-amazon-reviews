import pandas as pd # 导入pandas库，用于数据处理和分析
import matplotlib.pyplot as plt # 导入matplotlib库，用于数据可视化

# 设置matplotlib以支持中文显示，避免乱码
plt.rcParams['font.family'] = 'Microsoft YaHei' # 设置字体为微软雅黑，适用于Windows中文系统
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示为方块的问题

# 数据文件路径
file_path = r'C:\Users\19530\OneDrive\Desktop\sentiment_project\Reviews.csv' # 定义CSV文件的完整路径，r''表示原始字符串，避免转义符问题

# 1. 只读取前50000行数据
# 使用nrows参数指定只读取前50000行
df = pd.read_csv(file_path, nrows=50000) # 使用pandas的read_csv函数读取CSV文件的前50000行数据到DataFrame中

print("数据读取成功，已读取前50000行。") # 打印提示信息

# 2. 只保留 Text（评论文本）和 Score（评分）这两列
df = df[['Text', 'Score']] # 筛选DataFrame，只保留'Text'和'Score'两列
print("已成功保留 'Text' 和 'Score' 两列。") # 打印提示信息

# 3. 删除3分的数据，把1-2分标记为0（负面），4-5分标记为1（正面）
df = df[df['Score'] != 3] # 筛选DataFrame，删除'Score'列中值为3的行
print("已成功删除评分3的数据。") # 打印提示信息

# 定义一个函数，用于将评分转换为情感标签
def convert_score_to_sentiment(score):
    if score in [1, 2]: # 如果评分是1或2
        return 0 # 标记为0（负面）
    elif score in [4, 5]: # 如果评分是4或5
        return 1 # 标记为1（正面）
    else: # 其他情况（理论上在删除3分后，不会出现）
        return None # 返回空值

df['Sentiment'] = df['Score'].apply(convert_score_to_sentiment) # 对'Score'列应用转换函数，生成新的'Sentiment'列
df.dropna(subset=['Sentiment'], inplace=True) # 删除因为转换失败而产生的空值行（如果存在）
df['Sentiment'] = df['Sentiment'].astype(int) # 将'Sentiment'列的数据类型转换为整数
print("已成功将评分转换为情感标签（0为负面，1为正面）。") # 打印提示信息

# 4. 统计并打印正负样本数量
sentiment_counts = df['Sentiment'].value_counts() # 统计'Sentiment'列中0和1的数量
print("正面和负面样本数量：") # 打印提示信息
print(f"负面评论 (0): {sentiment_counts.get(0, 0)} 条") # 打印负面评论的数量
print(f"正面评论 (1): {sentiment_counts.get(1, 0)} 条") # 打印正面评论的数量

# 5. 画柱状图对比正负样本数量，正面(1)在左，负面(0)在右，固定顺序不依赖默认排序
# 确保顺序是正面(1)在左，负面(0)在右
# 重新创建一个Series来控制绘图顺序
ordered_counts = pd.Series([sentiment_counts.get(1, 0), sentiment_counts.get(0, 0)], index=['正面 (1)', '负面 (0)'])

plt.figure(figsize=(7, 6)) # 创建一个图形，并设置大小
ordered_counts.plot(kind='bar', color=['lightcoral', 'skyblue']) # 绘制柱状图，设置颜色
plt.title('电商评论情感数量对比', fontsize=14) # 设置图表标题，并设置字体大小
plt.xlabel('情感类型', fontsize=12) # 设置X轴标签，并设置字体大小
plt.ylabel('评论数量', fontsize=12) # 设置Y轴标签，并设置字体大小
plt.xticks(rotation=0, fontsize=10) # 设置X轴刻度标签，不旋转，并设置字体大小
plt.yticks(fontsize=10) # 设置Y轴刻度标签，并设置字体大小
plt.grid(axis='y', linestyle='--', alpha=0.7) # 添加Y轴网格线
plt.tight_layout() # 调整布局，避免标签重叠

# 保存图表为 output.png
output_path = r'D:\AI project\data wash\output.png' # 定义图片保存路径
plt.savefig(output_path) # 保存图表
print(f"柱状图已保存到：{output_path}") # 打印提示信息

