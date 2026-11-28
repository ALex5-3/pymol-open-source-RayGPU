'''
ray_gpu: GPU ray tracing must match the CPU ray tracer.

When PyMOL is built without GPU support, or no GPU is usable, or the scene
uses a feature the GPU path does not cover yet, ray_gpu falls back to the CPU
tracer and the images are identical. With a GPU the images may differ on a
handful of silhouette and shadow edge pixels (float rounding).
'''

import ctypes
import ctypes.util
import os

from pymol import cmd, testing

W, H = 200, 150


def _srand():
    name = 'ucrtbase' if os.name == 'nt' else ctypes.util.find_library('c')
    libc = ctypes.CDLL(name)
    return lambda: libc.srand(1)


@testing.requires_version('3.2')
class TestRayGpu(testing.PyMOLTestCase):

    def _compare(self, count=None, seed=False):
        # ray_texture 3 to 5 read a noise table that every render refills
        # with rand(), so seed it the same way before both renders
        srand = _srand() if seed else (lambda: None)
        cmd.set('ray_gpu', 0)
        srand()
        cpu = self.get_imagearray(width=W, height=H, ray=1)
        cmd.set('ray_gpu', 1)
        srand()
        gpu = self.get_imagearray(width=W, height=H, ray=1)
        cmd.set('ray_gpu', 0)
        if count is None:
            count = W * H // 500  # 0.2 % of pixels
        self.assertImageEqual(cpu, gpu, delta=8, count=count)

    def _scene(self, rep):
        cmd.fragment('trp')
        cmd.fragment('tyr')
        cmd.translate([6, 0, 0], 'tyr')
        cmd.show_as(rep)
        cmd.orient()
        cmd.set('orthoscopic', 1)

    def testSticks(self):
        self._scene('sticks')
        self._compare()

    def testSpheres(self):
        self._scene('spheres')
        self._compare()

    def testSurface(self):
        self._scene('surface')
        self._compare()

    def testCartoonOpaqueBackground(self):
        cmd.load(self.datafile('1oky-frag.pdb'))
        cmd.show_as('cartoon')
        cmd.orient()
        cmd.set('orthoscopic', 1)
        cmd.set('ray_opaque_background', 1)
        cmd.set('antialias', 2)
        self._compare()

    def testNoShadowsNoFog(self):
        self._scene('sticks')
        cmd.set('ray_shadows', 0)
        cmd.set('depth_cue', 0)
        self._compare()

    def testPerspective(self):
        self._scene('sticks')
        cmd.set('orthoscopic', 0)
        self._compare()

    def testPerspectiveSurfaceSpecLocal(self):
        self._scene('surface')
        cmd.set('orthoscopic', 0)
        cmd.set('ray_spec_local', 1)
        self._compare()

    def testDefaultSettings(self):
        # PyMOL defaults: perspective camera, light_count 2
        self._scene('sticks')
        cmd.set('orthoscopic', 0)
        cmd.set('light_count', 2)
        self._compare()

    def testMultipleLights(self):
        self._scene('spheres')
        cmd.set('light_count', 4)
        cmd.set('spec_count', 2)
        self._compare()

    def testOutline(self):
        self._scene('sticks')
        cmd.set('ray_trace_mode', 1)
        self._compare()

    def testOutlineModes(self):
        self._scene('surface')
        for mode in (2, 3):
            cmd.set('ray_trace_mode', mode)
            self._compare()

    def testOutlineRepeatable(self):
        # the CPU outline pass used to read an uninitialized buffer when
        # filling depth for fog, so two CPU renders could differ
        self._scene('sticks')
        cmd.set('ray_trace_mode', 1)
        cmd.set('ray_gpu', 0)
        a = self.get_imagearray(width=W, height=H, ray=1)
        b = self.get_imagearray(width=W, height=H, ray=1)
        self.assertImageEqual(a, b, count=0)

    def testTransparentSurface(self):
        cmd.load(self.datafile('1oky-frag.pdb'))
        cmd.show_as('cartoon')
        cmd.show('surface')
        cmd.set('transparency', 0.5)
        cmd.orient()
        cmd.set('orthoscopic', 1)
        self._compare()

    def testTransparentSticksPerspective(self):
        self._scene('sticks')
        cmd.show('spheres')
        cmd.set('stick_transparency', 0.5)
        cmd.set('sphere_transparency', 0.3)
        cmd.set('orthoscopic', 0)
        self._compare()

    def testTransparencyModes(self):
        self._scene('surface')
        cmd.set('transparency', 0.4)
        for mode in (1, 3):
            cmd.set('transparency_mode', mode)
            self._compare()

    def _cones(self):
        cones = []
        for k in range(12):
            x, y, z = (k % 4) * 4.0, (k // 4) * 4.0, (k % 3) * 2.0
            r1 = 1.0 + 0.1 * k
            r2 = (0.0, 0.3 * r1, 0.6 * r1)[k % 3]
            cones += [27.0, x, y, z, x + 2.0, y + 1.0 + 0.2 * k, z - 2.0, r1, r2,
                      1.0, 0.2, 0.2, 0.2, 0.4, 1.0, float(k % 2), float((k // 2) % 2)]
        cmd.load_cgo(cones, 'cones')
        cmd.orient('cones')
        cmd.turn('x', 25)

    def testCones(self):
        self._cones()
        cmd.set('orthoscopic', 1)
        self._compare()

    def testConesPerspective(self):
        self._cones()
        cmd.set('orthoscopic', 0)
        self._compare()

    def _clipped(self, rep):
        self._scene(rep)
        cmd.clip('slab', 4)

    def testInteriorColorSurface(self):
        # clipped surface: back faces show the interior color
        self._clipped('surface')
        cmd.set('ray_interior_color', 'red')
        self._compare()

    def testInteriorColorSpheresSticks(self):
        # the front plane cuts through spheres, cylinders and sausages
        for rep in ('spheres', 'sticks', 'cartoon'):
            cmd.delete('all')
            self._clipped(rep)
            cmd.show('sticks')
            cmd.set('ray_interior_color', 'blue')
            self._compare()

    def testInteriorColorPerspective(self):
        self._clipped('spheres')
        cmd.show('surface')
        cmd.set('orthoscopic', 0)
        cmd.set('ray_interior_color', 'green')
        self._compare()

    def testInteriorColorPerObject(self):
        # object level ray_interior_color (CRay::CheckInterior)
        self._clipped('surface')
        cmd.show('spheres')
        cmd.set('ray_interior_color', 'yellow', 'trp')
        cmd.set('ray_interior_color', 'orange', 'tyr')
        self._compare()

    def testInteriorOptions(self):
        self._clipped('surface')
        cmd.show('sticks')
        cmd.set('ray_interior_color', 'grey50')
        cmd.set('ray_interior_shadows', 1)
        cmd.set('ray_interior_reflect', 0.1)
        self._compare()
        cmd.set('ray_interior_mode', 2)
        self._compare()
        cmd.set('ray_interior_mode', 0)
        cmd.set('ray_interior_texture', 5)
        self._compare(seed=True)

    def testInteriorTransparent(self):
        self._clipped('surface')
        cmd.show('sticks')
        cmd.set('transparency', 0.4)
        cmd.set('ray_interior_color', 'red')
        self._compare()

    def testTextures(self):
        # ray_texture 2 to 5 are deterministic (3 to 5 use CRay::Random)
        for rep in ('surface', 'spheres'):
            cmd.delete('all')
            self._scene(rep)
            for mode in (2, 3, 4, 5):
                cmd.set('ray_texture', mode)
                self._compare(seed=True)

    def testTexturePerspective(self):
        self._scene('surface')
        cmd.show('sticks')
        cmd.set('orthoscopic', 0)
        cmd.set('ray_texture', 4)
        self._compare(seed=True)

    def testTextureNoise(self):
        # ray_texture 1 adds random noise (rand() on the CPU), so pixels
        # differ, but the images must stay alike on average
        self._scene('surface')
        cmd.set('ray_texture', 1)
        cmd.set('ray_gpu', 0)
        cpu = self.get_imagearray(width=W, height=H, ray=1).astype(float)
        cmd.set('ray_gpu', 1)
        gpu = self.get_imagearray(width=W, height=H, ray=1).astype(float)
        cmd.set('ray_gpu', 0)
        self.assertLess(abs(cpu.mean() - gpu.mean()), 1.0)
        self.assertLess(abs(cpu - gpu).mean(), 6.0)

    def testInteriorAtomic(self):
        # where clipped spheres overlap, the CPU picks the interior color by
        # its voxel map order, the GPU by primitive index: compare loosely
        self._clipped('spheres')
        cmd.show('surface')
        cmd.set('ray_interior_color', 'atomic')
        self._compare(count=W * H // 20)

    def testChromadepth(self):
        self._scene('surface')
        cmd.show('sticks')
        for mode in (1, 2):
            cmd.set('chromadepth', mode)
            self._compare()

    def testBlendColors(self):
        self._scene('sticks')
        cmd.bg_color('black')
        cmd.set('ray_blend_colors', 1)
        cmd.set('ray_blend_red', 0.3)
        self._compare()
