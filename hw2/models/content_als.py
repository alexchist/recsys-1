import numpy as np
from tqdm import tqdm


class ContentALS:
    def __init__(self, n_factors=64, n_iters=15, reg=0.01, alpha=1.0,
                 content_reg=0.1, random_state=42):
        self.n_factors = n_factors
        self.n_iters = n_iters
        self.reg = reg
        self.alpha = alpha
        self.content_reg = content_reg
        self.random_state = random_state

        self.user_factors = None
        self.item_biases = None
        self.W = None

    def _item_factors(self, E):
        return E @ self.W.T + self.item_biases

    def fit(self, R_csr, E, verbose=True):
        n_users, n_items = R_csr.shape
        emb_dim = E.shape[1]
        k = self.n_factors
        rng = np.random.default_rng(self.random_state)

        self.user_factors = rng.normal(0, 0.01, (n_users, k)).astype(np.float32)
        self.item_biases = np.zeros((n_items, k), dtype=np.float32)
        self.W = rng.normal(0, 0.01, (k, emb_dim)).astype(np.float32)

        R_csc = R_csr.tocsc()
        I_k = np.eye(k, dtype=np.float32)
        I_d = np.eye(emb_dim, dtype=np.float32)

        for it in range(self.n_iters):
            V = self._item_factors(E)

            VtV = V.T @ V
            for u in tqdm(range(n_users),
                          desc=f"ContentALS iter {it+1}/{self.n_iters} [users]",
                          leave=False, disable=not verbose):
                s, e = R_csr.indptr[u], R_csr.indptr[u + 1]
                idx = R_csr.indices[s:e]
                if len(idx) == 0:
                    continue
                conf_vals = self.alpha * R_csr.data[s:e]

                V_u = V[idx]

                A = VtV + V_u.T @ (V_u * conf_vals[:, None]) + self.reg * I_k

                b_vec = V_u.T @ (1.0 + conf_vals)
                self.user_factors[u] = np.linalg.solve(A, b_vec)

            U = self.user_factors
            UtU = U.T @ U
            content_proj = E @ self.W.T

            for i in tqdm(range(n_items),
                          desc=f"ContentALS iter {it+1}/{self.n_iters} [items]",
                          leave=False, disable=not verbose):
                s, e = R_csc.indptr[i], R_csc.indptr[i + 1]
                idx = R_csc.indices[s:e]
                if len(idx) == 0:
                    self.item_biases[i] = 0.0
                    continue
                conf_vals = self.alpha * R_csc.data[s:e]

                U_i = U[idx]

                content_scores = U_i @ content_proj[i]
                residual = (1.0 + conf_vals) - content_scores * (1.0 + conf_vals)

                A = UtU + U_i.T @ (U_i * conf_vals[:, None]) + self.reg * I_k

                b_target = U_i.T @ (1.0 + conf_vals) - A @ content_proj[i] + self.reg * content_proj[i]
                self.item_biases[i] = np.linalg.solve(A, b_target)

            V_current = self._item_factors(E)

            target = V_current - self.item_biases

            EtE = E.T @ E + self.content_reg * I_d
            self.W = np.linalg.solve(EtE, E.T @ target).T

            if verbose:
                V_final = self._item_factors(E)
                recon = np.sum(V_final ** 2)
                print(f"  Iter {it+1}: ||V||^2 = {recon:.2f}")

        return self

    def get_item_factors(self, E):
        return self._item_factors(E)

    def get_cold_start_factors(self, E_new):
        return E_new @ self.W.T
