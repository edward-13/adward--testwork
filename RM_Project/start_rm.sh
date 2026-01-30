# 1. 切换到项目文件夹 
cd /home/adward/Desktop/RM_Project

# 2. 记录启动日志
echo "Adward的视觉系统启动于: $(date)" >> boot_log.txt

# 3. 设置显示环境 
export DISPLAY=:0

# 4.运行 main.py
/usr/bin/python3 main.py
