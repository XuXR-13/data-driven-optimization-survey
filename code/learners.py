# Learners of Illustrations 16 - 19: regression trees, random forest, AdaBoost and LS-SVM.
# Each learner gives the prediction h(y) and the weights w^n(y) of FPtP.
# Note: y2 and y3 have many equal values, and numpy versions sort equal values in different orders. This changes a few
# trees, so the results of 16 - 18 can differ a little on other computers (much less than the confidence intervals).
import numpy as np
from numba import njit
from scipy.spatial.distance import cdist, pdist

N_TREES = 100
LEAVES = (1, 2, 4, 8, 16, 32)                    # smallest leaf size of a tree (chosen by cross-validation)
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0)     # penalty of LS-SVM (chosen by cross-validation)


# ---------- regression tree (CART) ----------
# A tree is (var, cut, child, mean). Node k is a leaf if var[k] = -1. Otherwise y goes to node child[k] if
# y[var[k]] <= cut[k], and to node child[k] + 1 if not. mean[k] is the average z in node k.
@njit(cache=True)
def grow_tree(Y, z, order, count, leaf):
    """Split each node at the covariate and value with the smallest squared error, with at least `leaf` points
    on both sides. Point n is used count[n] times. order[:, j] sorts the points by covariate j."""
    N, p = Y.shape
    K = z.shape[1]
    points = np.empty((p, N), np.int64)          # points of each node, sorted by covariate j
    for j in range(p):
        n = 0
        for i in order[:, j]:
            if count[i] > 0:
                points[j, n] = i
                n += 1
    var, child = np.full(2 * n, -1), np.zeros(2 * n, np.int64)
    cut, mean = np.zeros(2 * n), np.zeros((2 * n, K))
    start, end = np.zeros(2 * n, np.int64), np.zeros(2 * n, np.int64)
    total, left = np.zeros(K), np.zeros(K)
    goes_left, right = np.zeros(N, np.bool_), np.empty(n, np.int64)
    end[0], n_nodes, k = n, 1, 0
    while k < n_nodes:
        a, b = start[k], end[k]
        n_total, total[:] = 0, 0.0
        for i in points[0, a:b]:
            n_total += count[i]
            for m in range(K):
                total[m] += count[i] * z[i, m]
        best = 0.0                               # smallest squared error = largest sum of n * mean^2
        for m in range(K):
            mean[k, m] = total[m] / n_total
            best += total[m] * mean[k, m]
        best += 1e-12 * abs(best)
        # try all cuts
        for j in range(p):
            n_left, left[:] = 0, 0.0
            for s in range(a, b - 1):
                i = points[j, s]
                n_left += count[i]
                for m in range(K):
                    left[m] += count[i] * z[i, m]
                if n_total - n_left < leaf:
                    break
                y, y_next = Y[i, j], Y[points[j, s + 1], j]
                if n_left < leaf or y == y_next:
                    continue
                fit = 0.0
                for m in range(K):
                    fit += left[m] ** 2 / n_left + (total[m] - left[m]) ** 2 / (n_total - n_left)
                if fit > best:
                    best, var[k], cut[k] = fit, j, (y + y_next) / 2
        # split the node
        if var[k] >= 0:
            for i in points[0, a:b]:
                goes_left[i] = Y[i, var[k]] <= cut[k]
            for j in range(p):
                split, n_right = a, 0
                for s in range(a, b):
                    i = points[j, s]
                    if goes_left[i]:
                        points[j, split] = i
                        split += 1
                    else:
                        right[n_right] = i
                        n_right += 1
                points[j, split:b] = right[:n_right]
            child[k] = n_nodes
            start[n_nodes], end[n_nodes] = a, split
            start[n_nodes + 1], end[n_nodes + 1] = split, b
            n_nodes += 2
        k += 1
    return var[:n_nodes], cut[:n_nodes], child[:n_nodes], mean[:n_nodes]


@njit(cache=True)
def find_leaf(tree, Y):
    """Leaf of each row of Y."""
    var, cut, child, _ = tree
    leaves = np.zeros(len(Y), np.int64)
    for i in range(len(Y)):
        k = 0
        while var[k] >= 0:
            k = child[k] + (Y[i, var[k]] > cut[k])
        leaves[i] = k
    return leaves


def predict_tree(tree, Y):
    return tree[3][find_leaf(tree, Y)]


# ---------- random forest and AdaBoost: a list of trees and their votes (sum to 1) ----------
def random_forest(Y, z, leaf, rng):
    """100 trees, each on a random resample of the training set, with equal votes."""
    N, order = len(Y), np.argsort(Y, axis=0)
    counts = rng.multinomial(N, np.full(N, 1.0 / N), size=N_TREES)
    return [grow_tree(Y, z, order, count, leaf) for count in counts], np.full(N_TREES, 1.0 / N_TREES)


def adaboost(Y, z, leaf, rng):
    """AdaBoost.R2: up to 100 trees, one after another."""
    N, order = len(Y), np.argsort(Y, axis=0)
    p = np.full(N, 1.0 / N)                      # sampling probabilities
    trees, votes = [], []
    for _ in range(N_TREES):
        tree = grow_tree(Y, z, order, rng.multinomial(N, p), leaf)
        loss = np.linalg.norm(predict_tree(tree, Y) - z, axis=1)
        loss /= loss.max()
        e = p @ loss                             # average loss of this tree
        if e >= 0.5:
            break
        trees.append(tree)
        votes.append(np.log((1 - e) / e))        # a better tree has a larger vote
        p = p * (e / (1 - e)) ** (1 - loss)      # badly predicted points are sampled more often
        p /= p.sum()
    if not trees:
        trees, votes = [tree], [1.0]
    return trees, np.array(votes) / np.sum(votes)


def predict_trees(trees, votes, Y_new):
    """h(y): average prediction of the trees, weighted by the votes."""
    return sum(vote * predict_tree(tree, Y_new) for tree, vote in zip(trees, votes))


def weights_trees(trees, votes, Y, Y_new):
    """w^n(y): the points in the same leaf as y share the weight equally in each tree; then average over the trees."""
    W = np.zeros((len(Y_new), len(Y)))
    for tree, vote in zip(trees, votes):
        same_leaf = find_leaf(tree, Y_new)[:, None] == find_leaf(tree, Y)
        W += vote * same_leaf / same_leaf.sum(axis=1, keepdims=True)
    return W


# ---------- LS-SVM ----------
def weights_lssvm(Y, Y_new, gamma, lam):
    """w^n(y) such that h(y) = sum_n w^n(y) z^n. LS-SVM fits b + f(y) with squared loss and penalty lam ||f||^2,
    where f(y) = sum_n a_n k(y, y^n) and k is the Gaussian kernel. (b, a) solves [0 1'; 1 K + lam I] (b, a) = (0, z)."""
    def k(A, B):
        return np.exp(-gamma * cdist(A, B, "sqeuclidean"))
    N = len(Y)
    lhs = np.ones((N + 1, N + 1))
    lhs[0, 0] = 0.0
    lhs[1:, 1:] = k(Y, Y) + lam * np.eye(N)
    rhs = np.vstack([np.ones(len(Y_new)), k(Y, Y_new)])
    return np.linalg.solve(lhs, rhs)[1:].T


# ---------- training ----------
def cross_validate(fit_predict, options, Y, z, rng):
    """Option with the smallest squared prediction error in 5-fold cross-validation."""
    folds = np.array_split(rng.permutation(len(Y)), 5)

    def error(option):
        return sum(np.sum((fit_predict(np.delete(Y, f, 0), np.delete(z, f, 0), Y[f], option) - z[f]) ** 2)
                   for f in folds)
    return min(options, key=error)


def train_trees(grow, Y, z, rng):
    """grow is random_forest or adaboost."""
    leaf = cross_validate(lambda Y, z, Y_new, leaf: predict_trees(*grow(Y, z, leaf, rng), Y_new), LEAVES, Y, z, rng)
    return grow(Y, z, leaf, rng)


def train(learner, Y, z, Y_new, rng):
    """Prediction h(y) and weights w^n(y) at the new covariates."""
    if learner == "lssvm":
        gamma = 0.5 / np.median(pdist(Y, "sqeuclidean"))         # bandwidth: median distance
        lam = cross_validate(lambda Y, z, Y_new, lam: weights_lssvm(Y, Y_new, gamma, lam) @ z, LAMBDAS, Y, z, rng)
        W = weights_lssvm(Y, Y_new, gamma, lam)
        return W @ z, W
    trees, votes = train_trees({"forest": random_forest, "adaboost": adaboost}[learner], Y, z, rng)
    return predict_trees(trees, votes, Y_new), weights_trees(trees, votes, Y, Y_new)
