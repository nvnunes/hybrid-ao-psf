"""Store measured covariance pairs and evaluate the rectangular grid from them."""

from itertools import product

import numpy as np

from .covariance_grid import FUNCTIONS, component_shape

_AUTOCOVARIANCES = {"C_t_t", "C_Tt_Tt", "C_Tc_Tc"}


def _triangle_index(size, row, column):
    """Index the upper triangle in row order, including the diagonal."""
    first, second = np.minimum(row, column), np.maximum(row, column)
    return first * (2 * size - first + 1) // 2 + second - first


def _linear_nodes(axis, coordinate):
    """Return the lower and upper knots and their interpolation weights."""
    if len(axis) == 1:
        return ((np.zeros(len(coordinate), dtype=np.intp), np.ones(len(coordinate))),)
    lower = np.clip(
        np.searchsorted(axis, coordinate, side="right") - 1, 0, len(axis) - 2
    )
    fraction = (coordinate - axis[lower]) / (axis[lower + 1] - axis[lower])
    if np.all((fraction == 0.0) | (fraction == 1.0)):
        return ((lower + (fraction == 1.0), np.ones(len(coordinate))),)
    return (lower, 1 - fraction), (lower + 1, fraction)


class PackedCovarianceGrid:
    """Map each interpolation corner to measured field, feedback and component indices."""

    def __init__(self, name, axes, source_mapping, coma_components):
        self.axes = tuple(np.asarray(axis, dtype=float) for axis in axes)
        self.mapping = np.asarray(source_mapping, dtype=np.intp)
        self.left_filtered, self.right_filtered, _ = FUNCTIONS[name]
        self.left_components, self.right_components = component_shape(
            name, coma_components
        )
        self.left_strengths = len(axes[5]) if self.left_filtered else 1
        self.right_strengths = len(axes[-1]) if self.right_filtered else 1
        count = int(self.mapping.max()) + 1
        self.rows = count * self.left_strengths * self.left_components
        self.columns = count * self.right_strengths * self.right_components
        self.symmetric = name in _AUTOCOVARIANCES

    @property
    def shape(self):
        dimensions = (
            (self.rows * (self.rows + 1) // 2,)
            if self.symmetric
            else (self.rows, self.columns)
        )
        return (len(self.axes[0]), *dimensions)

    def _values(self, packed, plane, row, column):
        if self.symmetric:
            return packed[plane, _triangle_index(self.rows, row, column)]
        return packed[plane, row, column]

    def evaluate(self, packed, points):
        """Apply the rectangular multilinear weights to packed corner values."""
        points = np.asarray(points, dtype=float)
        nodes = []
        for dimension, (axis, coordinate) in enumerate(zip(self.axes, points.T, strict=True)):
            if len(axis) == 1:
                nodes.append(((np.zeros(len(points), dtype=np.intp), 1.0),))
                continue
            lower = np.clip(
                np.searchsorted(axis, coordinate, side="right") - 1, 0, len(axis) - 2
            )
            fraction = (coordinate - axis[lower]) / (axis[lower + 1] - axis[lower])
            if dimension == 0 and np.all((fraction == 0.0) | (fraction == 1.0)):
                matching_planes = lower + (fraction == 1.0)
                nodes.append(((matching_planes, 1.0),))
            else:
                nodes.append(((lower, 1.0 - fraction), (lower + 1, fraction)))

        left_components = np.arange(self.left_components)[None, :, None]
        right_components = np.arange(self.right_components)[None, None, :]
        result = np.zeros((len(points), self.left_components, self.right_components))
        for corner in product(*nodes):
            indices, fractions = zip(*corner)
            plane, x1, y1, x2, y2, *feedback = indices
            b1 = feedback[0] if self.left_filtered else 0
            b2 = feedback[-1] if self.right_filtered else 0
            first = (
                self.mapping[x1, y1] * self.left_strengths + b1
            ) * self.left_components
            second = (
                self.mapping[x2, y2] * self.right_strengths + b2
            ) * self.right_components
            row = first[:, None, None] + left_components
            column = second[:, None, None] + right_components
            weight = np.ones(len(points))
            for fraction in fractions:
                weight *= fraction
            result += (
                self._values(packed, plane[:, None, None], row, column)
                * weight[:, None, None]
            )
        return result

    def evaluate_field_pairs(self, packed, points, left_weights, right_weights):
        """Apply spline field weights and linear airmass and feedback weights."""
        count = left_weights.shape[1]
        left_lattice = np.arange(count)[:, None] * self.left_strengths
        right_lattice = np.arange(count)[:, None] * self.right_strengths
        left_components = np.arange(self.left_components)
        right_components = np.arange(self.right_components)
        airmass_nodes = _linear_nodes(self.axes[0], points[:, 0])
        constant = ((np.zeros(len(points), dtype=np.intp), np.ones(len(points))),)
        left_nodes = _linear_nodes(self.axes[5], points[:, 5]) if self.left_filtered else constant
        right_nodes = _linear_nodes(self.axes[-1], points[:, -1]) if self.right_filtered else constant
        result = np.zeros((len(points), self.left_components, self.right_components))
        for (plane, wa), (left, wl), (right, wr) in product(airmass_nodes, left_nodes, right_nodes):
            weights = wa * wl * wr
            active = np.flatnonzero(weights)
            keys, groups = np.unique(
                np.column_stack((plane[active], left[active], right[active])),
                return_inverse=True,
                axis=0,
            )
            groups = groups.reshape(-1)
            for group, (z, b1, b2) in enumerate(keys):
                queries = active[groups == group]
                support1 = np.flatnonzero(np.any(left_weights[queries] != 0, axis=0))
                support2 = np.flatnonzero(np.any(right_weights[queries] != 0, axis=0))
                row = (left_lattice[support1] + b1) * self.left_components + left_components
                col = (right_lattice[support2] + b2) * self.right_components + right_components
                table = self._values(packed, z, row[:, None, :, None], col[None, :, None, :])
                projected = np.einsum("qi,ijab->qjab", left_weights[np.ix_(queries, support1)], table)
                result[queries] += weights[queries, None, None] * np.einsum(
                    "qj,qjab->qab", right_weights[np.ix_(queries, support2)], projected
                )
        return result

    def pack(self, dense, measured_mask):
        """Pack the normalized measured pairs from a dense covariance table."""
        mapping = self.mapping.ravel()
        measured = np.flatnonzero(measured_mask)
        measured = measured[np.argsort(mapping[measured])]
        filled = np.flatnonzero(~measured_mask)
        cells = len(mapping)
        blocks = dense.reshape(
            len(dense),
            cells,
            cells,
            self.left_strengths,
            self.right_strengths,
            self.left_components,
            self.right_components,
        )
        packed = np.empty(self.shape, dtype=dense.dtype)
        tolerance = 16 * np.finfo(dense.dtype).eps
        rows_per_cell = self.left_strengths * self.left_components
        columns = np.arange(self.columns)
        for plane, (source, target) in enumerate(zip(blocks, packed, strict=True)):
            for cell in filled:
                representative = measured[mapping[cell]]
                if not np.array_equal(
                    source[cell], source[representative]
                ) or not np.array_equal(source[:, cell], source[:, representative]):
                    raise ValueError(
                        "filled covariance nodes differ from their measured source"
                    )
            for cell, representative in enumerate(measured):
                first = cell * rows_per_cell
                rows = (
                    source[representative, measured]
                    .transpose(1, 3, 0, 2, 4)
                    .reshape(rows_per_cell, self.columns)
                )
                if not self.symmetric:
                    target[first : first + rows_per_cell] = rows
                    continue
                for row, values in enumerate(rows, start=first):
                    start = _triangle_index(self.rows, row, row)
                    target[start : start + self.rows - row] = values[row:]
                indices = np.arange(first, first + rows_per_cell)[:, None]
                restored = self._values(packed, plane, indices, columns)
                if not np.allclose(
                    rows, restored, rtol=0, atol=tolerance * np.max(np.abs(rows))
                ):
                    raise ValueError(
                        "covariance autocovariance table is not symmetric to roundoff"
                    )
        return packed

    def expand(self, packed):
        """Reconstruct a dense normalized table for explicit table inspection."""
        shape = tuple(len(axis) for axis in self.axes) + (
            self.left_components,
            self.right_components,
        )
        dense = np.empty(shape, dtype=packed.dtype)
        mapping = self.mapping.ravel()
        cells = len(mapping)
        rows = mapping[
            :, None
        ] * self.left_strengths * self.left_components + np.arange(
            self.left_strengths * self.left_components
        )
        columns = (
            mapping[:, None] * self.right_strengths * self.right_components
            + np.arange(self.right_strengths * self.right_components)
        ).ravel()
        blocks = dense.reshape(
            len(dense),
            cells,
            cells,
            self.left_strengths,
            self.right_strengths,
            self.left_components,
            self.right_components,
        )
        for plane, table in enumerate(blocks):
            for cell, row in enumerate(rows):
                values = self._values(packed, plane, row[:, None], columns)
                table[cell] = values.reshape(
                    self.left_strengths,
                    self.left_components,
                    cells,
                    self.right_strengths,
                    self.right_components,
                ).transpose(2, 0, 3, 1, 4)
        dense.setflags(write=False)
        return dense.view()
