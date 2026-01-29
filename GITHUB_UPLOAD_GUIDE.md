# GitHub上传详细步骤

## 准备工作

### 1. 安装Git

如果还没有安装Git，先安装：

**Windows:**
- 下载：https://git-scm.com/download/win
- 安装后，右键任意文件夹，应该能看到"Git Bash Here"选项

**检查是否安装成功：**
```bash
git --version
```

### 2. 配置Git（首次使用）

```bash
# 设置用户名（你的GitHub用户名或真实姓名）
git config --global user.name "Your Name"

# 设置邮箱（你的GitHub邮箱）
git config --global user.email "your.email@example.com"

# 查看配置
git config --list
```

---

## 第一步：修改个人信息

在上传前，必须修改以下文件中的占位符：

### 1.1 修改 README.md

打开 `README.md`，修改以下3处：

**第51行：**
```bash
# 修改前
git clone https://github.com/yourusername/FastFD_backdoor.git

# 修改后（替换yourusername为你的GitHub用户名）
git clone https://github.com/zhangsan/FastFD_backdoor.git
```

**第218行：**
```bash
# 修改前
- GitHub Issues: [Issues](https://github.com/yourusername/FastFD_backdoor/issues)

# 修改后
- GitHub Issues: [Issues](https://github.com/zhangsan/FastFD_backdoor/issues)
```

**第219行：**
```bash
# 修改前
- Email: your.email@example.com

# 修改后
- Email: zhangsan@example.com
```

### 1.2 修改 setup.py

打开 `setup.py`，修改以下3处：

**第14行：**
```python
# 修改前
author="Your Name",

# 修改后
author="Zhang San",
```

**第15行：**
```python
# 修改前
author_email="your.email@example.com",

# 修改后
author_email="zhangsan@example.com",
```

**第19行：**
```python
# 修改前
url="https://github.com/yourusername/FastFD_backdoor",

# 修改后
url="https://github.com/zhangsan/FastFD_backdoor",
```

### 1.3 修改 LICENSE

打开 `LICENSE`，修改第3行：

```bash
# 修改前
Copyright (c) 2024 [Your Name]

# 修改后
Copyright (c) 2024 Zhang San
```

---

## 第二步：在GitHub网站创建仓库

### 2.1 登录GitHub

访问：https://github.com/login

### 2.2 创建新仓库

1. 点击右上角的 `+` 号
2. 选择 `New repository`

或者直接访问：https://github.com/new

### 2.3 填写仓库信息

```
Repository name: FastFD_backdoor
Description: Fast Feature Deviation-based Backdoor Detection
```

**重要设置：**
- ✅ 选择 `Public`（公开仓库）
- ❌ **不要勾选** "Add a README file"
- ❌ **不要勾选** "Add .gitignore"
- ❌ **不要勾选** "Choose a license"

（因为我们已经有这些文件了）

### 2.4 点击 "Create repository"

创建后，GitHub会显示一个页面，上面有仓库的URL，类似：
```
https://github.com/yourusername/FastFD_backdoor.git
```

**记住这个URL，后面会用到！**

---

## 第三步：本地初始化Git仓库

### 3.1 打开命令行

**Windows:**
- 方法1：在 `FastFD_backdoor` 文件夹中，按住 `Shift` 键，右键点击空白处，选择"在此处打开PowerShell窗口"
- 方法2：在 `FastFD_backdoor` 文件夹中，右键选择"Git Bash Here"

**或者使用命令行进入目录：**
```bash
cd D:\study\BackdoorBox\FastFD_backdoor
```

### 3.2 初始化Git仓库

```bash
git init
```

你会看到：
```
Initialized empty Git repository in D:/study/BackdoorBox/FastFD_backdoor/.git/
```

### 3.3 添加所有文件

```bash
git add .
```

**说明：**
- `.` 表示添加当前目录下的所有文件
- `.gitignore` 会自动忽略不需要上传的文件（如 README_CN.md）

### 3.4 查看将要提交的文件

```bash
git status
```

你会看到绿色的文件列表，这些是将要上传的文件。

**确认 README_CN.md 和 UPLOAD.md 不在列表中**（它们应该被忽略）

### 3.5 提交到本地仓库

```bash
git commit -m "Initial commit: FastFD v1.0.0"
```

你会看到类似：
```
[main (root-commit) abc1234] Initial commit: FastFD v1.0.0
 10 files changed, 1500 insertions(+)
 create mode 100644 README.md
 create mode 100644 fastfd.py
 ...
```

---

## 第四步：连接到GitHub远程仓库

### 4.1 添加远程仓库

```bash
git remote add origin https://github.com/yourusername/FastFD_backdoor.git
```

**注意：**
- 替换 `yourusername` 为你的GitHub用户名
- 这个URL就是第二步创建仓库后GitHub显示的URL

### 4.2 验证远程仓库

```bash
git remote -v
```

你会看到：
```
origin  https://github.com/yourusername/FastFD_backdoor.git (fetch)
origin  https://github.com/yourusername/FastFD_backdoor.git (push)
```

---

## 第五步：推送到GitHub

### 5.1 设置主分支名称

```bash
git branch -M main
```

### 5.2 推送到GitHub

```bash
git push -u origin main
```

**第一次推送会要求登录：**

#### 方法1：使用Personal Access Token（推荐）

如果提示输入密码，需要使用Personal Access Token：

1. 访问：https://github.com/settings/tokens
2. 点击 "Generate new token" → "Generate new token (classic)"
3. 设置：
   - Note: `FastFD Upload`
   - Expiration: `90 days` 或 `No expiration`
   - 勾选：`repo` (所有子选项)
4. 点击 "Generate token"
5. **复制生成的token**（只显示一次！）
6. 在命令行中：
   - Username: 输入你的GitHub用户名
   - Password: 粘贴刚才复制的token

#### 方法2：使用SSH（可选）

如果你配置了SSH密钥，可以使用SSH URL：
```bash
git remote set-url origin git@github.com:yourusername/FastFD_backdoor.git
git push -u origin main
```

### 5.3 等待上传完成

你会看到类似：
```
Enumerating objects: 15, done.
Counting objects: 100% (15/15), done.
Delta compression using up to 8 threads
Compressing objects: 100% (12/12), done.
Writing objects: 100% (15/15), 25.50 KiB | 2.55 MiB/s, done.
Total 15 (delta 2), reused 0 (delta 0), pack-reused 0
To https://github.com/yourusername/FastFD_backdoor.git
 * [new branch]      main -> main
Branch 'main' set up to track remote branch 'main' from 'origin'.
```

---

## 第六步：验证上传成功

### 6.1 访问你的GitHub仓库

打开浏览器，访问：
```
https://github.com/yourusername/FastFD_backdoor
```

### 6.2 检查内容

你应该能看到：
- ✅ README.md 正确显示
- ✅ 所有代码文件都在
- ✅ examples/ 和 tests/ 文件夹
- ❌ README_CN.md 不在（被.gitignore忽略了）
- ❌ UPLOAD.md 不在（被.gitignore忽略了）

---

## 完整命令总结

如果你已经修改好了所有个人信息，可以直接执行以下命令：

```bash
# 1. 进入项目目录
cd D:\study\BackdoorBox\FastFD_backdoor

# 2. 初始化Git仓库
git init

# 3. 添加所有文件
git add .

# 4. 提交到本地仓库
git commit -m "Initial commit: FastFD v1.0.0"

# 5. 添加远程仓库（替换yourusername）
git remote add origin https://github.com/yourusername/FastFD_backdoor.git

# 6. 设置主分支
git branch -M main

# 7. 推送到GitHub
git push -u origin main
```

---

## 常见问题

### Q1: 推送时提示 "Permission denied"

**解决方案：**
使用Personal Access Token而不是密码。参考第五步的"方法1"。

### Q2: 推送时提示 "remote: Repository not found"

**原因：** 远程仓库URL错误

**解决方案：**
```bash
# 查看当前远程仓库
git remote -v

# 删除错误的远程仓库
git remote remove origin

# 重新添加正确的远程仓库
git remote add origin https://github.com/yourusername/FastFD_backdoor.git
```

### Q3: 想要修改已经提交的内容

**如果还没有推送到GitHub：**
```bash
# 修改文件后
git add .
git commit --amend -m "Initial commit: FastFD v1.0.0"
```

**如果已经推送到GitHub：**
```bash
# 修改文件后
git add .
git commit -m "Update: fix typo"
git push
```

### Q4: 想要删除某个文件

```bash
# 从Git中删除，但保留本地文件
git rm --cached filename

# 提交删除
git commit -m "Remove filename"
git push
```

### Q5: README_CN.md 被上传了怎么办？

```bash
# 从Git中删除
git rm --cached README_CN.md

# 提交
git commit -m "Remove Chinese documentation"
git push
```

---

## 后续更新

如果以后需要更新代码：

```bash
# 1. 修改文件

# 2. 查看修改
git status

# 3. 添加修改
git add .

# 4. 提交
git commit -m "描述你的修改"

# 5. 推送
git push
```

---

## 完成！

上传成功后，你的仓库地址是：
```
https://github.com/yourusername/FastFD_backdoor
```

可以分享给别人，他们可以通过以下命令使用：
```bash
git clone https://github.com/yourusername/FastFD_backdoor.git
cd FastFD_backdoor
pip install -r requirements.txt
```

🎉 恭喜！你的FastFD项目已经成功上传到GitHub！
