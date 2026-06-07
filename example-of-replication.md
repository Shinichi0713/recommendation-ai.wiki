import numpy as np

def replication_padding(img, pad_width):
    """
    周辺画素の複製・拡張によるパディング
    
    Parameters
    ----------
    img : numpy.ndarray
        入力画像。(H, W) または (H, W, C) の形式。
    pad_width : int or tuple
        パディング幅。
        - int: 上下左右すべて同じ幅でパディング
        - (top, bottom, left, right): それぞれの方向の幅を指定
    
    Returns
    -------
    padded_img : numpy.ndarray
        パディング後の画像。
    """
    if isinstance(pad_width, int):
        top = bottom = left = right = pad_width
    else:
        top, bottom, left, right = pad_width
    
    H, W = img.shape[:2]
    
    # 上下左右の複製元となる帯状領域を抽出
    # 上側: 上端から top 行分
    top_src = img[:top, :]
    # 下側: 下端から bottom 行分
    bottom_src = img[-bottom:, :]
    # 左側: 左端から left 列分
    left_src = img[:, :left]
    # 右側: 右端から right 列分
    right_src = img[:, -right:]
    
    # パディング後のサイズ
    new_H = H + top + bottom
    new_W = W + left + right
    
    # 出力配列を初期化（チャンネル数は入力に合わせる）
    if img.ndim == 3:
        padded_img = np.zeros((new_H, new_W, img.shape[2]), dtype=img.dtype)
    else:
        padded_img = np.zeros((new_H, new_W), dtype=img.dtype)
    
    # 中央部分に元画像をコピー
    padded_img[top:top+H, left:left+W] = img
    
    # 上側パディング: 上端の帯をそのまま上に複製
    for i in range(top):
        padded_img[i, left:left+W] = top_src[min(i, top_src.shape[0]-1), :]
    
    # 下側パディング: 下端の帯をそのまま下に複製
    for i in range(bottom):
        idx = new_H - 1 - i
        src_idx = bottom_src.shape[0] - 1 - min(i, bottom_src.shape[0]-1)
        padded_img[idx, left:left+W] = bottom_src[src_idx, :]
    
    # 左側パディング: 左端の帯をそのまま左に複製
    for j in range(left):
        padded_img[top:top+H, j] = left_src[:, min(j, left_src.shape[1]-1)]
    
    # 右側パディング: 右端の帯をそのまま右に複製
    for j in range(right):
        idx = new_W - 1 - j
        src_idx = right_src.shape[1] - 1 - min(j, right_src.shape[1]-1)
        padded_img[top:top+H, idx] = right_src[:, src_idx]
    
    # 四隅のパディング（オプション: 左上・右上・左下・右下を埋める）
    # 左上
    for i in range(top):
        for j in range(left):
            padded_img[i, j] = img[0, 0]
    # 右上
    for i in range(top):
        for j in range(right):
            padded_img[i, new_W-1-j] = img[0, -1]
    # 左下
    for i in range(bottom):
        for j in range(left):
            padded_img[new_H-1-i, j] = img[-1, 0]
    # 右下
    for i in range(bottom):
        for j in range(right):
            padded_img[new_H-1-i, new_W-1-j] = img[-1, -1]
    
    return padded_img