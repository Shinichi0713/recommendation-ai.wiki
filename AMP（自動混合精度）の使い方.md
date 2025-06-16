PyTorchのAMP（自動混合精度: Automatic Mixed Precision）を使うことで、  
学習時の計算を一部float16（半精度）で行い、**GPUメモリ消費の削減**や**高速化**が期待できます。  
PyTorch公式の推奨パターンは以下の通りです。

---

## 1. 必要なimport
```python
from torch.cuda.amp import autocast, GradScaler
```

---

## 2. スケーラーの準備
```python
scaler = GradScaler()
```

---

## 3. 学習ループ内での使い方

```python
for data in dataloader:
    optimizer.zero_grad()
    # 1. autocastのスコープ内でforwardとloss計算
    with autocast():
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    # 2. スケーラーでlossをbackward
    scaler.scale(loss).backward()

    # 3. スケーラーでoptimizer.step
    scaler.step(optimizer)

    # 4. スケーラーの状態を更新
    scaler.update()
```

---

## 4. まとめた例

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for epoch in range(num_epochs):
    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```

---

## 注意点

- `autocast()`は**forwardパスと損失計算**の部分だけで使います（backwardやoptimizerは外）。
- `GradScaler`は**loss.backward()**と**optimizer.step()**をラップします。
- **バリデーションや推論時**は`autocast()`だけでOKです（`GradScaler`は不要）。

---

## 参考: 推論時

```python
with torch.no_grad():
    with autocast():
        outputs = model(inputs)
```

---

## まとめ

AMPを使う場合は  
- `with autocast():`ブロックでforwardとloss計算  
- `GradScaler`でbackwardとoptimizer.step  
この2つを組み合わせて使うのが正しい方法です。

---
