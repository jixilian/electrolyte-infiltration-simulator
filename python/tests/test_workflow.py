from __future__ import annotations

import base64
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from porousmedia.postprocessing import (
    _front_position,
    _phase_masks,
    process_density_snapshots,
    shortest_skeleton_path,
)
from porousmedia.preprocessing import (
    prepare_multiphase_geometry,
    prepare_singlephase_geometry,
    remove_isolated_pores,
    write_palabos_dat,
)
from porousmedia.vti import read_vti_array


class PreprocessingTests(unittest.TestCase):
    def test_multiphase_labels_and_matlab_ordered_dat(self) -> None:
        source = np.ones((3, 2, 2), dtype=np.uint8)
        source[1, 0, 0] = 0
        geometry = prepare_multiphase_geometry(source)
        self.assertEqual(geometry.shape, (6, 3, 2))
        self.assertTrue(np.all(geometry[:2] == 0))
        self.assertTrue(np.all(geometry[-2:] == 0))
        self.assertEqual(geometry[2, 0, 0], 1)
        self.assertEqual(geometry[2, 1, 0], 0)
        with tempfile.TemporaryDirectory() as temp:
            output = write_palabos_dat(Path(temp) / "geometry.dat", geometry)
            values = np.loadtxt(output, dtype=int)
            expected = np.concatenate([plane.ravel(order="F") for plane in geometry])
            np.testing.assert_array_equal(values, expected)

    def test_singlephase_fast_moves_z_slices_to_palabos_axis(self) -> None:
        source = np.arange(24).reshape((2, 3, 4))
        geometry = prepare_singlephase_geometry(source, fast=True)
        self.assertEqual(geometry.shape, (4, 2, 3))
        np.testing.assert_array_equal(geometry[2], source[:, :, 2])

    def test_singlephase_labeled_mode_does_not_add_padding(self) -> None:
        source = np.ones((3, 3, 2), dtype=np.uint8)
        geometry = prepare_singlephase_geometry(source)
        self.assertEqual(geometry.shape, (2, 3, 3))

    def test_previous_slice_center_omission_matches_matlab_indexing(self) -> None:
        source = np.ones((3, 3, 3), dtype=np.uint8)
        source[1, 1, 0] = 0
        geometry = prepare_multiphase_geometry(source)
        self.assertEqual(geometry[3, 1, 1], 2)

    def test_largest_pore_component_uses_requested_connectivity(self) -> None:
        source = np.ones((5, 5, 5), dtype=np.uint8)
        source[1:3, 1:3, 1:3] = 0
        source[4, 4, 4] = 0
        cleaned, before, after = remove_isolated_pores(source, 6)
        self.assertEqual(before, 9 / 125)
        self.assertEqual(after, 8 / 125)
        self.assertEqual(cleaned[4, 4, 4], 1)


class PostprocessingTests(unittest.TestCase):
    def test_phase_masks_and_front(self) -> None:
        density = np.array([[[0.0]], [[0.5]], [[1.0]], [[2.0]]])
        nonwetting, wetting = _phase_masks(density)
        self.assertEqual(_front_position(nonwetting), 4)
        np.testing.assert_array_equal(nonwetting[:, 0, 0], [False, False, True, True])
        np.testing.assert_array_equal(wetting[:, 0, 0], [False, True, False, False])

    def test_saturation_excludes_masked_density_sentinels(self) -> None:
        values = np.array([0, 0, 0.4, -0.4, 0.5, 2, 1, 0, 0, 0], dtype=float)
        xml = (
            '<VTKFile type="ImageData" byte_order="LittleEndian">'
            '<ImageData WholeExtent="0 9 0 0 0 0"><Piece>'
            '<PointData><DataArray type="Float64" Name="Density" format="ascii">'
            + " ".join(map(str, values))
            + "</DataArray></PointData></Piece></ImageData></VTKFile>"
        )
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "rho1_00000001.vti").write_text(xml, encoding="utf-8")
            results = process_density_snapshots(folder)
        self.assertAlmostEqual(results[0].wetting_saturation, 2 / 3)

    def test_shortest_skeleton_path_for_straight_breakthrough(self) -> None:
        pore = np.zeros((5, 3, 3), dtype=bool)
        pore[:, 1, 1] = True
        length, skeleton = shortest_skeleton_path(pore)
        self.assertEqual(length, 4.0)
        self.assertEqual(np.count_nonzero(skeleton), 5)

    def test_vti_inline_binary_uses_vtk_x_fastest_order(self) -> None:
        values = np.array([1.25, 2.5, 3.75, 4.0], dtype="<f8")
        encoded = (
            base64.b64encode(struct.pack("<I", values.nbytes)).decode("ascii")
            + base64.b64encode(values.tobytes()).decode("ascii")
        )
        xml = (
            '<VTKFile type="ImageData" byte_order="LittleEndian" header_type="UInt32">'
            '<ImageData WholeExtent="0 1 0 1 0 0"><Piece>'
            '<PointData><DataArray type="Float64" Name="Density" format="binary">'
            f"{encoded}</DataArray></PointData></Piece></ImageData></VTKFile>"
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.vti"
            path.write_text(xml, encoding="utf-8")
            actual = read_vti_array(path, "Density")
        np.testing.assert_array_equal(actual[:, :, 0], [[1.25, 3.75], [2.5, 4.0]])

    def test_vti_appended_base64_payload(self) -> None:
        values = np.array([4.5, 5.5], dtype="<f8")
        encoded = (
            base64.b64encode(struct.pack("<I", values.nbytes)).decode("ascii")
            + base64.b64encode(values.tobytes()).decode("ascii")
        )
        xml = (
            '<VTKFile type="ImageData" byte_order="LittleEndian" header_type="UInt32">'
            '<ImageData WholeExtent="0 1 0 0 0 0"><Piece>'
            '<PointData><DataArray type="Float64" Name="Density" format="appended" offset="0"/>'
            '</PointData></Piece></ImageData>'
            f'<AppendedData encoding="base64">\n_{encoded}</AppendedData></VTKFile>'
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "appended.vti"
            path.write_text(xml, encoding="utf-8")
            actual = read_vti_array(path, "Density")
        np.testing.assert_array_equal(actual[:, 0, 0], values)


if __name__ == "__main__":
    unittest.main()
