'''
ray_gpu: GPU ray tracing must match the CPU ray tracer.

When PyMOL is built without GPU support, or no GPU is usable, or the scene
uses a feature the GPU path does not cover yet, ray_gpu falls back to the CPU
tracer and the images are identical. With a GPU the images may differ on a
handful of silhouette and shadow edge pixels (float rounding).
'''

from pymol import cmd, testing

W, H = 200, 150


@testing.requires_version('3.2')
class TestRayGpu(testing.PyMOLTestCase):

    def _compare(self, count=None):
        cmd.set('ray_gpu', 0)
        cpu = self.get_imagearray(width=W, height=H, ray=1)
        cmd.set('ray_gpu', 1)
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

    def testFallbackInteriorColor(self):
        # ray_interior_color is not on the GPU yet: falls back, images identical
        self._scene('surface')
        cmd.set('ray_interior_color', 'red')
        cmd.clip('slab', 4)
        self._compare(count=0)

    def _anti_on_cpu_vs_gpu(self):
        # the same GPU trace, folded down by the CPU (PYMOL_RAY_GPU_ANTI=0)
        # and by the GPU: integer math on both sides, so no pixel may differ
        import os
        cmd.set('ray_gpu', 1)
        os.environ['PYMOL_RAY_GPU_ANTI'] = '0'
        try:
            cpu_fold = self.get_imagearray(width=W, height=H, ray=1)
        finally:
            del os.environ['PYMOL_RAY_GPU_ANTI']
        gpu_fold = self.get_imagearray(width=W, height=H, ray=1)
        cmd.set('ray_gpu', 0)
        self.assertImageEqual(cpu_fold, gpu_fold, count=0)

    def testAntialiasLevels(self):
        self._scene('sticks')
        cmd.set('ray_opaque_background', 0)  # transparent corners
        for level in (2, 3, 4):
            cmd.set('antialias', level)
            self._compare()
            self._anti_on_cpu_vs_gpu()

    def testAntialiasTransparentOutline(self):
        # ray_trace_mode raises the supersampling level by one
        self._scene('surface')
        cmd.set('transparency', 0.4)
        for mode, level in ((0, 3), (1, 2), (3, 3)):
            cmd.set('ray_trace_mode', mode)
            cmd.set('antialias', level)
            self._compare()
            self._anti_on_cpu_vs_gpu()
