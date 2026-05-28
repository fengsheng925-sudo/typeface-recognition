import numpy as np
import cv2

def binarize(gray):     #输入灰度图像，输出二值图像
    _,binary=cv2.threshold(gray,0,255,
                           cv2.THRESH_BINARY_INV+  #反色处理，白色做前景
                           cv2.THRESH_OTSU)     #大律法OTSU 自动二值化
    return binary


# 1. 字体宽度特征 (1维)
def stroke_width_features(binary):
    def run_length_stats(arr_id):
        runs=[]
        count=0
        for v in arr_id:
            if v>0 :     #如果是前景像素，计数器加1
                count+=1
            else: 
                if count>1:        #只有一个的话可能是噪声，不算入统计
                    runs.append(count)
                count=0
        if count>1:
            runs.append(count)
        if not runs:
            return 0.0,0.0
        return np.mean(runs),np.var(runs)  #返回平均值和方差
    
    h_runs,h_vars=[],[]
    v_runs,v_vars=[],[]

    rows,cols=binary.shape

    for r in np.linspace(0,rows-1,min(20,rows),dtype=int): 
        med,var=run_length_stats(binary[r,:])
        h_runs.append(med)
        h_vars.append(var)

    for c in np.linspace(0,cols-1,min(20,cols),dtype=int):
        med,var=run_length_stats(binary[:,c])
        v_runs.append(med)
        v_vars.append(var)

    return np.array([
        np.median(h_runs) if h_runs else 0.0,   #水平方向的中位数
        np.median(h_vars) if h_vars else 0.0,   #水平方向方差的中位数
        np.median(v_runs) if v_runs else 0.0,
        np.median(v_vars) if v_vars else 0.0,
    ],dtype=np.float32)   #保存为32位浮点数数组

# 2. 字形比例特征 (1维)
def glyph_ratio(binary):
    return np.sum(binary>0)/binary.size  #前景像素占总像素的比例
  
# 3. Hu矩特征 (7维)
def hu_moments_features(binary):
    # 查找外围轮廓
    contours,_=cv2.findCountours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(7,dtype=np.float32)  #如果没有轮廓，返回全零特征
    
    cnt=max(contours,key=cv2.contourArea)   #选择面积最大的轮廓
    if len(cnt)<3:
        return np.zeros(7,dtype=np.float32)  #轮廓点太少无法计算矩特征
    
    moments=cv2.moments(cnt)   #计算矩特征  
    hu=cv2.HuMoments(moments)  #Hu矩特征是一个7维的数组，包含了图像的形状信息
    hu=np.abs(hu.flatten)    #取绝对值并展平为1维数组
    hu=np.log(hu+1e-10)   #对特征取对数，避免数值过大或过小
    return hu.astype(np.float32)  

# 4. 投影特征 (10维+10维)
def projuction_features(binary,bins=10):
    h_proj=np.sum(binary>0,axis=1).astype(np.float32)  #水平方向的投影,每行有多少白色像素
    v_proj=np.sum(binary>0,axis=0).astype(np.float32)  #每列有多少白色像素
    
    def downsample(arr,n):
        if len(arr)==0:
            return np.zeros(n,dtype=np.float32)
        m=max(arr.max(),1)
        seg=len(arr)//n         #等宽分成n段
        if seg<1:
            seg=1
        out=[]
        for i in range(n):
            start=i*seg
            end=start+seg if i<n-1 else len(arr)
            out.append(np.mean*(arr[start:end]) if end>start else 0.0)    #计算每段的平均值
        return np.array(out,dtype=np.float32)
    return np.concatenate([downsample(h_proj,bins),downsample(v_proj,bins)])

# 5. 梯度特征 (8维)
def gradient_features(binary,bins=8):
    grad_x=cv2.Sobel(binary,cv2.CV_32F,1,0,ksize=3)  #计算水平梯度
    grad_y=cv2.Sobel(binary,cv2.CV_32F,0,1,ksize=3)  #计算垂直梯度
    mag=np.sqrt(grad_x**2+grad_y**2)  #梯度幅值
    angle=np.arctan2(grad_y,grad_x)   #梯度方向

    msak=mag>np.percentile(mag,70)  #只统计强边缘
    angles=angle[msak]
    angles=np.abs(angles) % 180  #对称化，方向只关心0~180   

    hist,_=np.histogram(angles,bins=bins,range=(0,180))  #计算方向直方图
    hist=hist.astype(np.float32)
    hist/=(hist.sum()+1e-10)  
    return hist

# 6. 网格密度特征 (25维)
def grid_density_features(binary,grid=5):
    h,w=binary.shape
    feats=[]
    for i in range(grid):
        for j in range(grid):
            r1,r2=i*h//grid,(i+1)*h//grid
            c1,c2=j*w//grid,(j+1)*w//grid
            block=binary[r1:r2,c1:c2]
            feats.append(np.sum(block>0)/block.size)
    return np.array(feats,dtype=np.float32)

# 7. 衬线检测特征 (1维)
def serif_feature(binary):
    h,w=binary.shape
    top_zone=binary[:h//5,:]
    bot_zone=binary[4*h//5:]

    def short_run_density(zone):
        short=0   #短划计数
        total=0   #横向笔画计数
        threshold=max(2,w//12)   #短划长度阈值，不能太短也不能太长

        for row in zone:
            count=0
            for v in row:
                if v>0:
                    count+=1       #统计连续的白色像素
                else:
                    if count>1: 
                        total+=1        #统计横向笔画
                        if count<threshold:   
                           short+=1     #统计短划
                    count=0
            if count>1:
                total+=1  
                if count<threshold:   
                    short+=1
        if total==0:
            return 0.0
        return short/total
    return np.array([short_run_density(top_zone)+short_run_density(bot_zone)/2],dtype=np.float32)

def extract_features(gray):
    binary=binarize(gray)

    feats=np.concatenate([
        stroke_width_features(binary),   #4维   
        [glyph_ratio(binary)],          #1维
        hu_moments_features(binary),    #7维    
        projuction_features(binary),     #10维+10维
        gradient_features(binary),       #8维
        grid_density_features(binary),   #25维
        serif_feature(binary),          #1维
    ])

    feats=np.nan_to_num(feats,nan=0.0,positive=0.0,negative=0.0)
    return feats.astype(np.float32)

def feature_names():
    names=[]
    names+=[f"stroke_med_h",f"stroke_var_h",f"stroke_med_v",f"stroke_var_v"]
    names+=["glyph_ratio"]
    names+=[f"hu_{i}" for i in range(7)]
    names+=[f"proj_h_{i}" for i in range(10)]
    names+=[f"proj_v_{i}" for i in range(10)]
    names+=[f"grad_dir_{i}" for i in range(8)]
    names+=[f"grid_{i}_{j}" for i in range(5) for j in range(5)]
    names+=["serif_feature"]
    return names
