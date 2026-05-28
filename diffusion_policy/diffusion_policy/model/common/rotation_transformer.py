from typing import Union
import torch
import numpy as np
import functools
try:
    import pytorch3d.transforms as pt
except ImportError:
    # Lite stub for environments without pytorch3d. Implements axis_angle/quat/
    # rotation_6d/matrix conversions via scipy. Used when abs_action=False, where
    # this class is instantiated but never called.
    from scipy.spatial.transform import Rotation as _R
    class _PT3D:
        @staticmethod
        def _to_np(x):
            return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        @staticmethod
        def _wrap(arr, ref):
            return torch.as_tensor(arr, dtype=ref.dtype, device=ref.device) if isinstance(ref, torch.Tensor) else arr
        @classmethod
        def axis_angle_to_matrix(cls, aa):
            arr = cls._to_np(aa).reshape(-1, 3)
            m = _R.from_rotvec(arr).as_matrix().reshape(*cls._to_np(aa).shape[:-1], 3, 3)
            return cls._wrap(m, aa)
        @classmethod
        def matrix_to_axis_angle(cls, m):
            arr = cls._to_np(m).reshape(-1, 3, 3)
            aa = _R.from_matrix(arr).as_rotvec().reshape(*cls._to_np(m).shape[:-2], 3)
            return cls._wrap(aa, m)
        @classmethod
        def quaternion_to_matrix(cls, q):
            arr = cls._to_np(q).reshape(-1, 4)
            # pytorch3d quaternion convention: (w, x, y, z); scipy: (x, y, z, w)
            arr_sc = arr[:, [1, 2, 3, 0]]
            mat = _R.from_quat(arr_sc).as_matrix().reshape(*cls._to_np(q).shape[:-1], 3, 3)
            return cls._wrap(mat, q)
        @classmethod
        def matrix_to_quaternion(cls, m):
            arr = cls._to_np(m).reshape(-1, 3, 3)
            q_sc = _R.from_matrix(arr).as_quat()  # (x,y,z,w)
            q_pt = q_sc[:, [3, 0, 1, 2]].reshape(*cls._to_np(m).shape[:-2], 4)
            return cls._wrap(q_pt, m)
        @classmethod
        def rotation_6d_to_matrix(cls, r6d):
            # Zhou et al. continuous 6D rep -> 3x3 matrix
            x = cls._to_np(r6d).reshape(-1, 6)
            a1, a2 = x[:, :3], x[:, 3:]
            b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
            b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
            b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
            b3 = np.cross(b1, b2)
            m = np.stack([b1, b2, b3], axis=-1).reshape(*cls._to_np(r6d).shape[:-1], 3, 3)
            return cls._wrap(m, r6d)
        @classmethod
        def matrix_to_rotation_6d(cls, m):
            arr = cls._to_np(m).reshape(-1, 3, 3)
            r6d = arr[:, :, :2].reshape(-1, 6).reshape(*cls._to_np(m).shape[:-2], 6)
            return cls._wrap(r6d, m)
        @classmethod
        def euler_angles_to_matrix(cls, eul, convention):
            arr = cls._to_np(eul).reshape(-1, 3)
            m = _R.from_euler(convention, arr).as_matrix().reshape(*cls._to_np(eul).shape[:-1], 3, 3)
            return cls._wrap(m, eul)
        @classmethod
        def matrix_to_euler_angles(cls, m, convention):
            arr = cls._to_np(m).reshape(-1, 3, 3)
            eul = _R.from_matrix(arr).as_euler(convention).reshape(*cls._to_np(m).shape[:-2], 3)
            return cls._wrap(eul, m)
    pt = _PT3D

class RotationTransformer:
    valid_reps = [
        'axis_angle',
        'euler_angles',
        'quaternion',
        'rotation_6d',
        'matrix'
    ]

    def __init__(self, 
            from_rep='axis_angle', 
            to_rep='rotation_6d', 
            from_convention=None,
            to_convention=None):
        """
        Valid representations

        Always use matrix as intermediate representation.
        """
        assert from_rep != to_rep
        assert from_rep in self.valid_reps
        assert to_rep in self.valid_reps
        if from_rep == 'euler_angles':
            assert from_convention is not None
        if to_rep == 'euler_angles':
            assert to_convention is not None

        forward_funcs = list()
        inverse_funcs = list()

        if from_rep != 'matrix':
            funcs = [
                getattr(pt, f'{from_rep}_to_matrix'),
                getattr(pt, f'matrix_to_{from_rep}')
            ]
            if from_convention is not None:
                funcs = [functools.partial(func, convention=from_convention) 
                    for func in funcs]
            forward_funcs.append(funcs[0])
            inverse_funcs.append(funcs[1])

        if to_rep != 'matrix':
            funcs = [
                getattr(pt, f'matrix_to_{to_rep}'),
                getattr(pt, f'{to_rep}_to_matrix')
            ]
            if to_convention is not None:
                funcs = [functools.partial(func, convention=to_convention) 
                    for func in funcs]
            forward_funcs.append(funcs[0])
            inverse_funcs.append(funcs[1])
        
        inverse_funcs = inverse_funcs[::-1]
        
        self.forward_funcs = forward_funcs
        self.inverse_funcs = inverse_funcs

    @staticmethod
    def _apply_funcs(x: Union[np.ndarray, torch.Tensor], funcs: list) -> Union[np.ndarray, torch.Tensor]:
        x_ = x
        if isinstance(x, np.ndarray):
            x_ = torch.from_numpy(x)
        x_: torch.Tensor
        for func in funcs:
            x_ = func(x_)
        y = x_
        if isinstance(x, np.ndarray):
            y = x_.numpy()
        return y
        
    def forward(self, x: Union[np.ndarray, torch.Tensor]
        ) -> Union[np.ndarray, torch.Tensor]:
        return self._apply_funcs(x, self.forward_funcs)
    
    def inverse(self, x: Union[np.ndarray, torch.Tensor]
        ) -> Union[np.ndarray, torch.Tensor]:
        return self._apply_funcs(x, self.inverse_funcs)


def test():
    tf = RotationTransformer()

    rotvec = np.random.uniform(-2*np.pi,2*np.pi,size=(1000,3))
    rot6d = tf.forward(rotvec)
    new_rotvec = tf.inverse(rot6d)

    from scipy.spatial.transform import Rotation
    diff = Rotation.from_rotvec(rotvec) * Rotation.from_rotvec(new_rotvec).inv()
    dist = diff.magnitude()
    assert dist.max() < 1e-7

    tf = RotationTransformer('rotation_6d', 'matrix')
    rot6d_wrong = rot6d + np.random.normal(scale=0.1, size=rot6d.shape)
    mat = tf.forward(rot6d_wrong)
    mat_det = np.linalg.det(mat)
    assert np.allclose(mat_det, 1)
    # rotaiton_6d will be normalized to rotation matrix
