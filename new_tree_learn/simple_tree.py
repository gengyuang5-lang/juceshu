from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import math


@dataclass
class TreeNode:#树节点
    is_leaf: bool
    prediction: Optional[Any] = None
    feature: Optional[str] = None
    threshold: Optional[float] = None#决策边界（max基尼增益）
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    def to_dict(self) -> Dict[str, Any]:
        if self.is_leaf:
            return {"leaf": True, "prediction": self.prediction}
        return {
            "leaf": False,
            "feature": self.feature,
            "threshold": self.threshold,
            "left": self.left.to_dict() if self.left else None,
            "right": self.right.to_dict() if self.right else None,
        }


def unique(values: List[Any]) -> List[Any]:
    seen = set()#去重
    out = []
    for v in values:
        if v not in seen:
            seen.add(v)#记录已经出现的值
            out.append(v)#记录去重后的值
    return out


def gini_impurity(y: List[Any]) -> float:#基尼不纯度
    n = len(y)
    if n == 0:
        return 0.0
    counts: Dict[Any, int] = {}
    for v in y:
        counts[v] = counts.get(v, 0) + 1
    return 1.0 - sum((c / n) ** 2 for c in counts.values())
    #Gini = 1 − Σ p_k²，p_k为第k个类别的概率
    #Gini越小，数据集的纯度越高


def best_split_numeric(x: List[float], y: List[Any]) -> Optional[Tuple[float, float]]:
    pairs = sorted(zip(x, y), key=lambda t: t[0])#按x排序
    x_sorted = [a for a, _ in pairs]#属性列数据
    y_sorted = [b for _, b in pairs]#目标列数据
    uniq = unique(x_sorted)#去重
    if len(uniq) <= 1:
        return None
    thresholds = [(uniq[i] + uniq[i + 1]) / 2.0 for i in range(len(uniq) - 1)]#阈值
    parent = gini_impurity(y_sorted)#基尼不纯度
    best_gain = -1.0
    best_thr = None
    for thr in thresholds:
        y_left = [yv for xv, yv in zip(x_sorted, y_sorted) if xv <= thr]#左子树 目标列数据
        y_right = [yv for xv, yv in zip(x_sorted, y_sorted) if xv > thr]#右子树 目标列数据
        if not y_left or not y_right:#如果左子树或右子树为空，跳过
            continue
        impurity = (len(y_left) * gini_impurity(y_left) + len(y_right) * gini_impurity(y_right)) / len(y_sorted)#基尼不纯度
        gain = parent - impurity
        if gain > best_gain:#信息增益
            best_gain = gain
            best_thr = thr
    if best_thr is None:#如果阈值为空，返回None
        return None
    return best_thr, best_gain


class SimpleDecisionTree:#简单决策树
    def __init__(self, max_depth: Optional[int] = None, min_samples_leaf: int = 1, random_state: int = 42) -> None:
        self.max_depth = max_depth#最大深度
        self.min_samples_leaf = int(min_samples_leaf)#最小样本数
        self.random_state = int(random_state)
        self.root: Optional[TreeNode] = None#根节点
        self.feature_names_: List[str] = []
        self._label_maps: Dict[str, Dict[Any, int]] = {}#标签映射

    def fit(self, X_rows: List[Dict[str, Any]], y: List[Any]) -> "SimpleDecisionTree":#训练
        self.feature_names_ = list(X_rows[0].keys()) if X_rows else []
        # Basic NA + label encoding
        cols = self.feature_names_
        # 构建标签映射 非数值
        # build label maps for non-numeric
        for c in cols:
            # detect numeric
            def is_num(v: Any) -> bool:
                try:
                    float(v)
                    return True
                except Exception:
                    return False
            if not all(is_num(row.get(c)) for row in X_rows if row.get(c) is not None):
                uniques = unique([row.get(c, "") for row in X_rows])#去重
                self._label_maps[c] = {v: i for i, v in enumerate(uniques)}
        X_num: List[List[float]] = []
        for row in X_rows:
            vec: List[float] = []#创建一个空列表
            for c in cols:
                v = row.get(c)
                if c in self._label_maps:
                    vec.append(float(self._label_maps[c].get(v, -1)))#将标签映射添加到vec列表中
                else:
                    try:
                        vec.append(float(v) if v is not None else 0.0)#将数值添加到vec列表中
                    except Exception:
                        vec.append(0.0)
            X_num.append(vec)#将vec列表添加到X_num列表中
        self.root = self._build_tree(X_num, y, cols, 0)
        return self

    def _build_tree(self, X: List[List[float]], y: List[Any], features: List[str], depth: int) -> TreeNode:
        if len(unique(y)) == 1:#如果目标列数据唯一，返回叶节点
            return TreeNode(is_leaf=True, prediction=y[0])
        if self.max_depth is not None and depth >= self.max_depth:#如果最大深度达到，返回叶节点
            return TreeNode(is_leaf=True, prediction=self._majority(y))
        if len(X) <= self.min_samples_leaf:#如果样本数小于最小样本数，返回叶节点
            return TreeNode(is_leaf=True, prediction=self._majority(y))
        best_gain = -1.0#最佳信息增益
        best_j = None
        best_thr = None
        for j in range(len(features)):
            split = best_split_numeric([row[j] for row in X], y)#最佳分割
            if not split:
                continue
            thr, gain = split#阈值，信息增益
            if gain > best_gain:
                best_gain = gain
                best_j = j#最佳特征 下标 
                best_thr = thr
        if best_j is None or best_gain <= 0:
            return TreeNode(is_leaf=True, prediction=self._majority(y))
        left_X, left_y, right_X, right_y = [], [], [], []
        for row, yy in zip(X, y):
            if row[best_j] <= best_thr:
                left_X.append(row)
                left_y.append(yy)
            else:
                right_X.append(row)
                right_y.append(yy)
        return TreeNode(
            is_leaf=False,
            feature=features[best_j],
            threshold=float(best_thr),
            left=self._build_tree(left_X, left_y, features, depth + 1),
            right=self._build_tree(right_X, right_y, features, depth + 1),
        )

    def _majority(self, y: List[Any]) -> Any:
        counts: Dict[Any, int] = {}
        for v in y:
            counts[v] = counts.get(v, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]

    def predict(self, X_rows: List[Dict[str, Any]]) -> List[Any]:
        preds: List[Any] = []
        for row in X_rows:
            vec: Dict[str, float] = {}
            for c in self.feature_names_:
                v = row.get(c)
                if c in self._label_maps:
                    vec[c] = float(self._label_maps[c].get(v, -1))
                else:
                    try:
                        vec[c] = float(v) if v is not None else 0.0
                    except Exception:
                        vec[c] = 0.0
            preds.append(self._predict_row(vec))
        return preds

    def _predict_row(self, row: Dict[str, float]) -> Any:
        n = self.root
        while n and not n.is_leaf:
            if row.get(n.feature, 0.0) <= float(n.threshold):
                n = n.left
            else:
                n = n.right
        return n.prediction if n else None

    def export_text(self) -> str:
        def rec(n: TreeNode, d: int) -> List[str]:
            ind = "  " * d
            if n.is_leaf:
                return [f"{ind}Leaf -> predict {n.prediction}"]
            out = [f"{ind}if {n.feature} <= {n.threshold:.6g}:"]
            out += rec(n.left, d + 1)
            out += [f"{ind}else:"]
            out += rec(n.right, d + 1)
            return out
        return "(empty tree)" if not self.root else "\n".join(rec(self.root, 0))


