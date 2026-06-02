import numpy as np


def _sigmoid(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _mat_struct_to_dict(mat_obj):
    if isinstance(mat_obj, np.ndarray):
        if mat_obj.dtype == object:
            return [_mat_struct_to_dict(x) for x in mat_obj.tolist()]
        return mat_obj
    if hasattr(mat_obj, '_fieldnames'):
        return {field: _mat_struct_to_dict(getattr(mat_obj, field)) for field in mat_obj._fieldnames}
    return mat_obj


def _weighted_least_squares(X, y, weights):
    if y.ndim == 1:
        y = y[:, np.newaxis]
    w = np.sqrt(weights).reshape(-1, 1)
    Xw = X * w
    yw = y * w
    theta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    return theta


def _safe_normalize(vec):
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        return vec
    return vec / norm


class HilomotTreeNode:
    def __init__(self, parent=None, w=None, kappa=1.0, center=None, parameter=None, name=None):
        self.parent = parent
        self.w = w
        self.kappa = kappa
        self.center = center
        self.parameter = parameter
        self.left = None
        self.right = None
        self.is_leaf = True
        self.name = name or 'leaf'

    def split(self, w, kappa, center):
        self.w = w
        self.kappa = kappa
        self.center = center
        self.is_leaf = False
        self.left = HilomotTreeNode(parent=self, name=f'{self.name}_L')
        self.right = HilomotTreeNode(parent=self, name=f'{self.name}_R')
        return self.left, self.right

    def set_parameter(self, parameter):
        self.parameter = parameter

    def predict(self, X_design):
        return X_design @ self.parameter


class HilomotRegressor:
    def __init__(self, max_leafs=8, smoothness=1.0, min_samples_per_leaf=10, demanded_membership_value=0.8, oblique=True):
        self.max_leafs = max_leafs
        self.smoothness = smoothness
        self.min_samples_per_leaf = min_samples_per_leaf
        self.demanded_membership_value = demanded_membership_value
        self.oblique = oblique
        self.root = HilomotTreeNode(name='root')
        self.n_outputs = None
        self.n_features = None
        self.input_min = None
        self.input_scale = None
        self.output_min = None
        self.output_scale = None

    def iter_tree_nodes(self):
        if self.root is None:
            return

        stack = [(self.root, 0)]
        while stack:
            node, depth = stack.pop()
            yield node, depth
            if node.right is not None:
                stack.append((node.right, depth + 1))
            if node.left is not None:
                stack.append((node.left, depth + 1))

    def tree_depth(self):
        max_depth = 0
        for _, depth in self.iter_tree_nodes():
            if depth > max_depth:
                max_depth = depth
        return max_depth

    def count_leaves(self):
        return sum(1 for node, _ in self.iter_tree_nodes() if node.is_leaf)

    def tree_plot_data(self):
        if self.root is None:
            return {"nodes": [], "edges": [], "depth": 0, "leaf_count": 0}

        nodes = []
        edges = []
        leaf_cursor = [0]

        def recurse(node, depth):
            if node.is_leaf or (node.left is None and node.right is None):
                x_pos = float(leaf_cursor[0])
                leaf_cursor[0] += 1
            else:
                child_positions = []
                if node.left is not None:
                    left_pos = recurse(node.left, depth + 1)
                    child_positions.append(left_pos)
                    edges.append((node.name, node.left.name, "L"))
                if node.right is not None:
                    right_pos = recurse(node.right, depth + 1)
                    child_positions.append(right_pos)
                    edges.append((node.name, node.right.name, "R"))
                x_pos = float(np.mean(child_positions)) if child_positions else float(leaf_cursor[0])

            nodes.append(
                {
                    "name": node.name,
                    "x": x_pos,
                    "depth": depth,
                    "is_leaf": bool(node.is_leaf),
                    "w": None if node.w is None else np.asarray(node.w, dtype=float),
                    "kappa": None if node.kappa is None else float(node.kappa),
                }
            )
            return x_pos

        recurse(self.root, 0)
        return {
            "nodes": nodes,
            "edges": edges,
            "depth": self.tree_depth(),
            "leaf_count": self.count_leaves(),
        }

    def _make_design_matrix(self, X):
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        ones = np.ones((X.shape[0], 1))
        return np.hstack([ones, X])

    def _scale_input(self, X):
        if self.input_min is None:
            return X
        return (X - self.input_min) / self.input_scale

    def _scale_output(self, y):
        if self.output_min is None:
            return y
        return (y - self.output_min) / self.output_scale

    def _unscale_output(self, y):
        if self.output_min is None:
            return y
        return y * self.output_scale + self.output_min

    def _compute_leaf_validities(self, Z):
        leaf_nodes = []
        phis = []

        def recurse(node, phi_parent):
            if node.is_leaf:
                leaf_nodes.append(node)
                phis.append(phi_parent)
                return
            projection = Z @ node.w[:-1] + node.w[-1]
            psi = _sigmoid(-(node.kappa / self.smoothness) * projection)
            recurse(node.left, phi_parent * psi)
            recurse(node.right, phi_parent * (1.0 - psi))

        recurse(self.root, np.ones(Z.shape[0]))
        return leaf_nodes, np.vstack(phis).T

    def _leaf_outputs(self, X_design, leaf_nodes):
        outputs = []
        for leaf in leaf_nodes:
            outputs.append(X_design @ leaf.parameter)
        return np.stack(outputs, axis=2)

    def _leaf_loss(self, y, leaf_phi, outputs):
        residuals = y[:, :, np.newaxis] - outputs
        weighted_sq = (leaf_phi[:, np.newaxis, :] * residuals ** 2).sum(axis=0)
        return weighted_sq.mean(axis=0)

    def _mean_loss(self, y, y_pred):
        return np.mean((y - y_pred) ** 2)

    def _proposal_directions(self, Z, weights):
        n_features = Z.shape[1]
        directions = []
        for d in range(n_features):
            unit = np.zeros(n_features)
            unit[d] = 1.0
            directions.append(unit)

        if not self.oblique:
            return directions

        weights_sum = weights.sum()
        if weights_sum > 0:
            mean = np.average(Z, axis=0, weights=weights)
            Zc = Z - mean
            cov = (weights[:, None] * Zc).T @ Zc
            try:
                eigvals, eigvecs = np.linalg.eigh(cov)
                principal = eigvecs[:, -1]
                if np.linalg.norm(principal) > 1e-12:
                    directions.append(_safe_normalize(principal))
            except np.linalg.LinAlgError:
                pass
        return directions

    def _estimate_split_kappa(self, Z, phi_worst, direction, bias):
        projection = Z @ direction + bias
        delta_center = 0.01 * (Z.max(axis=0) - Z.min(axis=0))
        delta_center = np.where(np.abs(delta_center) < 1e-12, 1e-12, delta_center)
        kappa_center = 20.0 / np.linalg.norm(delta_center)
        psi_center = _sigmoid(-(kappa_center / self.smoothness) * projection)
        phi_left_center = phi_worst * psi_center
        phi_right_center = phi_worst * (1.0 - psi_center)

        if phi_left_center.sum() < self.min_samples_per_leaf or phi_right_center.sum() < self.min_samples_per_leaf:
            return None

        center_left = np.average(Z, axis=0, weights=phi_left_center)
        center_right = np.average(Z, axis=0, weights=phi_right_center)
        delta_center = center_left - center_right
        norm_delta = np.linalg.norm(delta_center)
        if norm_delta < 1e-12:
            return None

        kappa_center = 20.0 / norm_delta
        return self._adjust_kappa(Z, phi_worst, direction, bias, kappa_center)

    def _adjust_kappa(self, Z, phi_worst, direction, bias, kappa_ini):
        if self.demanded_membership_value is None:
            return kappa_ini

        projection = Z @ direction + bias
        idx_parent = phi_worst > 1e-9
        if not np.any(idx_parent):
            return kappa_ini

        idx_child1 = projection >= 0
        idx_child2 = ~idx_child1
        idx_child1 = idx_parent & idx_child1
        idx_child2 = idx_parent & idx_child2

        if not np.any(idx_child1) or not np.any(idx_child2):
            return kappa_ini

        psi = _sigmoid(-(kappa_ini / self.smoothness) * projection[idx_child1])
        psi_comp = 1.0 - _sigmoid(-(kappa_ini / self.smoothness) * projection[idx_child2])

        psi_combined = np.concatenate([psi, psi_comp])
        if psi_combined.size == 0:
            return kappa_ini

        psi_limit = 0.6
        diff = np.abs(psi_combined - psi_limit)
        idx_min = np.argmin(diff)

        if psi_combined[idx_min] >= self.demanded_membership_value:
            return kappa_ini

        combined_indices = np.concatenate([np.where(idx_child1)[0], np.where(idx_child2)[0]])
        z_min = Z[combined_indices[idx_min], :]
        denom = z_min @ direction + bias
        if abs(denom) < 1e-12:
            return kappa_ini

        kappa = abs(self.smoothness * np.log(1.0 / self.demanded_membership_value - 1.0) / denom)
        return min(kappa, kappa_ini * 3.0)

    def _optimize_split_direction_2d(self, X_design, Z, y, leaf_nodes, leaf_phi, worst_leaf, phi_worst, center, initial_direction):
        try:
            from scipy.optimize import minimize_scalar
        except ImportError:
            return initial_direction, None

        def objective(theta):
            direction = np.array([np.cos(theta), np.sin(theta)])
            bias = -direction.dot(center)
            kappa = self._estimate_split_kappa(Z, phi_worst, direction, bias)
            if kappa is None:
                return 1e6

            projection = Z @ direction + bias
            psi = _sigmoid(-(kappa / self.smoothness) * projection)
            phi_left = phi_worst * psi
            phi_right = phi_worst * (1.0 - psi)
            if phi_left.sum() < self.min_samples_per_leaf or phi_right.sum() < self.min_samples_per_leaf:
                return 1e6

            theta_left = _weighted_least_squares(X_design, y, phi_left)
            theta_right = _weighted_least_squares(X_design, y, phi_right)
            output_left = X_design @ theta_left
            output_right = X_design @ theta_right
            candidate_prediction = (leaf_phi[:, np.newaxis, :] * self._leaf_outputs(X_design, leaf_nodes)).sum(axis=2)
            candidate_prediction -= phi_worst[:, np.newaxis] * (X_design @ worst_leaf.parameter)
            candidate_prediction += phi_left[:, np.newaxis] * output_left + phi_right[:, np.newaxis] * output_right
            return self._mean_loss(y, candidate_prediction)

        result = minimize_scalar(objective, bounds=(0.0, 2.0 * np.pi), method='bounded', options={'maxiter': 100})
        if not result.success:
            return initial_direction, None

        opt_direction = np.array([np.cos(result.x), np.sin(result.x)])
        bias = -opt_direction.dot(center)
        kappa = self._estimate_split_kappa(Z, phi_worst, opt_direction, bias)
        return opt_direction, kappa

    def _choose_best_split(self, X_design, Z, y, leaf_nodes, leaf_phi, worst_index):
        worst_leaf = leaf_nodes[worst_index]
        phi_worst = leaf_phi[:, worst_index]
        if phi_worst.sum() < self.min_samples_per_leaf:
            return None

        directions = self._proposal_directions(Z, phi_worst)
        if len(directions) == 0:
            return None

        current_outputs = self._leaf_outputs(X_design, leaf_nodes)
        current_prediction = (leaf_phi[:, np.newaxis, :] * current_outputs).sum(axis=2)
        current_loss = self._mean_loss(y, current_prediction)

        best_candidate = None
        best_loss = current_loss
        best_split = None

        center = np.average(Z, axis=0, weights=phi_worst)
        for direction in directions:
            direction = _safe_normalize(direction)
            if self.oblique and direction.shape[0] == 2:
                direction, direction_kappa = self._optimize_split_direction_2d(
                    X_design, Z, y, leaf_nodes, leaf_phi, worst_leaf, phi_worst, center, direction)
            else:
                direction_kappa = None

            bias = -direction.dot(center)
            w = np.concatenate([direction, np.array([bias])])
            kappa = direction_kappa if direction_kappa is not None else self._estimate_split_kappa(Z, phi_worst, direction, bias)
            if kappa is None:
                continue

            projection = Z @ w[:-1] + w[-1]
            psi = _sigmoid(-(kappa / self.smoothness) * projection)
            phi_left = phi_worst * psi
            phi_right = phi_worst * (1.0 - psi)
            if phi_left.sum() < self.min_samples_per_leaf or phi_right.sum() < self.min_samples_per_leaf:
                continue

            theta_left = _weighted_least_squares(X_design, y, phi_left)
            theta_right = _weighted_least_squares(X_design, y, phi_right)
            output_left = X_design @ theta_left
            output_right = X_design @ theta_right
            candidate_prediction = current_prediction - phi_worst[:, np.newaxis] * (X_design @ worst_leaf.parameter) + phi_left[:, np.newaxis] * output_left + phi_right[:, np.newaxis] * output_right
            candidate_loss = self._mean_loss(y, candidate_prediction)

            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_candidate = {
                    'w': w,
                    'kappa': kappa,
                    'center': center,
                    'theta_left': theta_left,
                    'theta_right': theta_right,
                    'phi_left': phi_left,
                    'phi_right': phi_right,
                }

        return best_candidate

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        self.n_features = X.shape[1]
        self.n_outputs = y.shape[1]
        self.input_min = X.min(axis=0)
        self.input_scale = np.maximum(X.max(axis=0) - X.min(axis=0), 1.0)
        self.output_min = y.min(axis=0)
        self.output_scale = np.maximum(y.max(axis=0) - y.min(axis=0), 1.0)
        Xs = (X - self.input_min) / self.input_scale
        ys = (y - self.output_min) / self.output_scale

        X_design = self._make_design_matrix(Xs)
        self.root = HilomotTreeNode(name='root')
        root_theta = _weighted_least_squares(X_design, ys, np.ones(X_design.shape[0]))
        self.root.set_parameter(root_theta)

        for iteration in range(1, self.max_leafs):
            leaf_nodes, leaf_phi = self._compute_leaf_validities(Xs)
            outputs = self._leaf_outputs(X_design, leaf_nodes)
            prediction = (leaf_phi[:, np.newaxis, :] * outputs).sum(axis=2)
            losses = np.mean((ys[:, np.newaxis, :] - outputs) ** 2 * leaf_phi[:, np.newaxis, :], axis=(0, 2))
            leaf_scores = np.sum(leaf_phi * np.mean((ys[:, np.newaxis, :] - outputs) ** 2, axis=2), axis=0)
            worst_index = np.argmax(leaf_scores)

            candidate = self._choose_best_split(X_design, Xs, ys, leaf_nodes, leaf_phi, worst_index)
            if candidate is None:
                break

            worst_leaf = leaf_nodes[worst_index]
            left, right = worst_leaf.split(candidate['w'], candidate['kappa'], candidate['center'])
            left.set_parameter(candidate['theta_left'])
            right.set_parameter(candidate['theta_right'])

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        Xs = (X - self.input_min) / self.input_scale
        X_design = self._make_design_matrix(Xs)
        leaf_nodes, leaf_phi = self._compute_leaf_validities(Xs)
        
        # CRITICAL: Normalize phi to get validity values (VFV)
        # sum(validity) = 1 per sample, prevents overshoots
        phi_sum = leaf_phi.sum(axis=1, keepdims=True)
        validity = np.divide(leaf_phi, phi_sum,
                            where=phi_sum != 0,
                            out=np.zeros_like(leaf_phi, dtype=float))
        
        outputs = self._leaf_outputs(X_design, leaf_nodes)
        prediction = (validity[:, np.newaxis, :] * outputs).sum(axis=2)
        prediction = self._unscale_output(prediction)
        if prediction.shape[1] == 1:
            return prediction.ravel()
        return prediction

    def score(self, X, y):
        y_pred = self.predict(X)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        return 1.0 - np.mean((y - y_pred) ** 2) / np.var(y, axis=0).mean()

    def to_dict(self):
        def serialize_node(node):
            data = {
                'w': None if node.w is None else np.asarray(node.w),
                'kappa': float(node.kappa) if node.kappa is not None else None,
                'center': None if node.center is None else np.asarray(node.center),
                'parameter': None if node.parameter is None else np.asarray(node.parameter),
                'left': None,
                'right': None,
            }
            if node.left is not None:
                data['left'] = serialize_node(node.left)
            if node.right is not None:
                data['right'] = serialize_node(node.right)
            return data

        return {
            'n_features': self.n_features,
            'n_outputs': self.n_outputs,
            'input_min': None if self.input_min is None else np.asarray(self.input_min),
            'input_scale': None if self.input_scale is None else np.asarray(self.input_scale),
            'output_min': None if self.output_min is None else np.asarray(self.output_min),
            'output_scale': None if self.output_scale is None else np.asarray(self.output_scale),
            'smoothness': float(self.smoothness),
            'max_leafs': int(self.max_leafs),
            'min_samples_per_leaf': int(self.min_samples_per_leaf),
            'tree': serialize_node(self.root),
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(max_leafs=int(data.get('max_leafs', 8)),
                  smoothness=float(data.get('smoothness', 1.0)),
                  min_samples_per_leaf=int(data.get('min_samples_per_leaf', 10)),
                  demanded_membership_value=float(data.get('demanded_membership_value', 0.8)))
        obj.n_features = int(data.get('n_features')) if data.get('n_features') is not None else None
        obj.n_outputs = int(data.get('n_outputs')) if data.get('n_outputs') is not None else None
        obj.input_min = np.asarray(data.get('input_min')) if data.get('input_min') is not None else None
        obj.input_scale = np.asarray(data.get('input_scale')) if data.get('input_scale') is not None else None
        obj.output_min = np.asarray(data.get('output_min')) if data.get('output_min') is not None else None
        obj.output_scale = np.asarray(data.get('output_scale')) if data.get('output_scale') is not None else None

        def deserialize_node(node_data, parent=None, name='node'):
            node = HilomotTreeNode(parent=parent,
                                   w=None if node_data.get('w') is None else np.asarray(node_data.get('w')).ravel(),
                                   kappa=None if node_data.get('kappa') is None else float(node_data.get('kappa')),
                                   center=None if node_data.get('center') is None else np.asarray(node_data.get('center')).ravel(),
                                   parameter=None if node_data.get('parameter') is None else np.asarray(node_data.get('parameter')).astype(float),
                                   name=name)
            if node_data.get('left') is not None:
                node.is_leaf = False
                node.left = deserialize_node(node_data.get('left'), parent=node, name=f'{name}_L')
            if node_data.get('right') is not None:
                node.is_leaf = False
                node.right = deserialize_node(node_data.get('right'), parent=node, name=f'{name}_R')
            return node

        obj.root = deserialize_node(data['tree'], name='root')
        return obj

    @classmethod
    def from_mat(cls, path, variable_name=None):
        from scipy.io import loadmat
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        if variable_name is None:
            keys = [k for k in mat.keys() if not k.startswith('__')]
            if len(keys) == 1:
                variable_name = keys[0]
            else:
                raise ValueError('MAT file contains multiple top-level variables. Pass variable_name explicitly.')
        data = mat[variable_name]
        if hasattr(data, '_fieldnames'):
            data = _mat_struct_to_dict(data)
        elif isinstance(data, np.ndarray) and data.dtype == object:
            data = _mat_struct_to_dict(data)
        return cls.from_dict(data)

    def save_mat(self, path, variable_name='model'):
        from scipy.io import savemat
        data = self.to_dict()
        savemat(path, {variable_name: data})

