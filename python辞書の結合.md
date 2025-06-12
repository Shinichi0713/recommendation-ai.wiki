複数の辞書を結合して新たな辞書を生成
dict(), {}
辞書の生成に使われるdict()および{}では、**をつけて複数の辞書を指定できる。例は辞書2つだが、3つ以上でもよい。

関連記事: [Pythonで関数の引数にリスト、タプル、辞書を展開して渡す](https://note.nkmk.me/python-argument-expand/)
d1 = {'k1': 1, 'k2': 2}
d2 = {'k3': 3, 'k4': 4}

d = dict(**d1, **d2)
print(d)
# {'k1': 1, 'k2': 2, 'k3': 3, 'k4': 4}

d = {**d1, **d2}
print(d)
# {'k1': 1, 'k2': 2, 'k3': 3, 'k4': 4}
source: [dict_merge.py](https://github.com/nkmk/python-snippets/blob/4b7166aa526ba4f3ed25af4db6d97aa93ff51ac2/notebook/dict_merge.py#L1-L10)
引数に指定する複数の辞書のキーが重複している場合、dict()ではエラーになるので注意。{}では後ろ（右側）の辞書の値で上書きされる。

d1 = {'k1': 1, 'k2': 2}
d2 = {'k1': 100, 'k3': 3, 'k4': 4}

# d = dict(**d1, **d2)
# TypeError: dict() got multiple values for keyword argument 'k1'

d = {**d1, **d2}
print(d)
# {'k1': 100, 'k2': 2, 'k3': 3, 'k4': 4}
source: [dict_merge.py](https://github.com/nkmk/python-snippets/blob/4b7166aa526ba4f3ed25af4db6d97aa93ff51ac2/notebook/dict_merge.py#L12-L20)
辞書の生成についての詳細は以下の記事を参照。

関連記事: [Pythonで辞書を作成するdict()と波括弧、辞書内包表記](https://note.nkmk.me/python-dict-create/)