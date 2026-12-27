"""Native macOS Metal GPU renderer via PyObjC (zero metal-cpp, zero stb_image.h)."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
from typing import Optional, Set

import numpy as np
from PIL import Image

from .camera import Camera, col_major_mul, look_at_matrix, make_orthographic_matrix
from .shaders import SHADOW_SHADER_SRC, SKY_SHADER_SRC, TERRAIN_SHADER_SRC
from .terrain import HeightMap

SKYBOX_VERTICES = np.array(
    [
        # +X (right) — inward CCW from origin
        [+1, -1, -1], [+1, -1, +1], [+1, +1, +1], [+1, -1, -1], [+1, +1, +1], [+1, +1, -1],
        # -X (left) — inward CCW from origin
        [-1, -1, +1], [-1, -1, -1], [-1, +1, -1], [-1, -1, +1], [-1, +1, -1], [-1, +1, +1],
        # +Y (zenith sky) — inward CCW from origin
        [-1, +1, -1], [+1, +1, -1], [+1, +1, +1], [-1, +1, -1], [+1, +1, +1], [-1, +1, +1],
        # -Y (nadir) — inward CCW from origin
        [-1, -1, +1], [+1, -1, +1], [+1, -1, -1], [-1, -1, +1], [+1, -1, -1], [-1, -1, -1],
        # +Z (back) — inward CCW from origin
        [+1, -1, +1], [-1, -1, +1], [-1, +1, +1], [+1, -1, +1], [-1, +1, +1], [+1, +1, +1],
        # -Z (forward) — inward CCW from origin
        [-1, -1, -1], [+1, -1, -1], [+1, +1, -1], [-1, -1, -1], [+1, +1, -1], [-1, +1, -1],
    ],
    dtype=np.float32,
)


def pack_frame_data(
    view_cols: np.ndarray,
    cam_pos: np.ndarray,
    aspect: float,
    light_vp_cols: np.ndarray,
    light_dir: np.ndarray,
    fov_deg: float = 65.0,
) -> bytes:
    """Pack `FrameData` matching MSL layout (`float4x4`, `float4`, `float4x4`, `float4` = 160 bytes)."""
    return (
        np.ascontiguousarray(view_cols, dtype=np.float32).tobytes()
        + struct.pack("<4f", float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]), float(aspect))
        + np.ascontiguousarray(light_vp_cols, dtype=np.float32).tobytes()
        + struct.pack("<4f", float(light_dir[0]), float(light_dir[1]), float(light_dir[2]), float(fov_deg))
    )


class MetalHeightMapRenderer:
    """Pure-Python macOS Metal renderer running the full shadow-mapped Perlin bump terrain & skybox pipeline."""

    def __init__(self, samples: int = 300, width: float = 300.0) -> None:
        import Metal

        self.Metal = Metal
        self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise RuntimeError("Metal GPU device unavailable in current environment.")

        self.command_queue = self.device.newCommandQueue()
        self.height_map = HeightMap(num_samples_per_row=samples, width=width)
        self.height_map.build()
        self.camera = Camera(start_pos=(0.0, 5.0, 8.0))
        self.camera.pitch(-8.0)
        self.walk_grounded = False
        self.keys_down: Set[str] = set()

        self.light_pos = np.array([100.0, 100.0, 0.0], dtype=np.float32)
        self.light_dir = -self.light_pos / float(np.linalg.norm(self.light_pos))

        self._build_pipelines()
        self._build_buffers()
        self._build_skybox()

    def _compile_lib(self, src: str):
        lib, err = self.device.newLibraryWithSource_options_error_(src, None, None)
        if lib is None:
            raise RuntimeError(f"Metal shader compile failed: {err}")
        return lib

    def _build_pipelines(self) -> None:
        Metal = self.Metal
        terr_lib = self._compile_lib(TERRAIN_SHADER_SRC)
        p_desc = Metal.MTLRenderPipelineDescriptor.alloc().init()
        p_desc.setVertexFunction_(terr_lib.newFunctionWithName_("vertexMain"))
        p_desc.setFragmentFunction_(terr_lib.newFunctionWithName_("fragmentMain"))
        p_desc.colorAttachments().objectAtIndexedSubscript_(0).setPixelFormat_(Metal.MTLPixelFormatBGRA8Unorm_sRGB)
        p_desc.setDepthAttachmentPixelFormat_(Metal.MTLPixelFormatDepth32Float)
        self.terrain_pso, err = self.device.newRenderPipelineStateWithDescriptor_error_(p_desc, None)
        if self.terrain_pso is None:
            raise RuntimeError(f"Terrain PSO error: {err}")

        d_desc = Metal.MTLDepthStencilDescriptor.alloc().init()
        d_desc.setDepthCompareFunction_(Metal.MTLCompareFunctionLess)
        d_desc.setDepthWriteEnabled_(True)
        self.depth_state = self.device.newDepthStencilStateWithDescriptor_(d_desc)

        sh_tex_desc = Metal.MTLTextureDescriptor.texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            Metal.MTLPixelFormatDepth32Float, 4096, 4096, False
        )
        sh_tex_desc.setUsage_(Metal.MTLTextureUsageRenderTarget | Metal.MTLTextureUsageShaderRead)
        sh_tex_desc.setStorageMode_(Metal.MTLStorageModePrivate)
        self.shadow_tex = self.device.newTextureWithDescriptor_(sh_tex_desc)

        sh_lib = self._compile_lib(SHADOW_SHADER_SRC)
        sh_desc = Metal.MTLRenderPipelineDescriptor.alloc().init()
        sh_desc.setVertexFunction_(sh_lib.newFunctionWithName_("shadowVertex"))
        sh_desc.setFragmentFunction_(None)
        sh_desc.setDepthAttachmentPixelFormat_(Metal.MTLPixelFormatDepth32Float)
        self.shadow_pso, err = self.device.newRenderPipelineStateWithDescriptor_error_(sh_desc, None)
        if self.shadow_pso is None:
            raise RuntimeError(f"Shadow PSO error: {err}")

        sh_d = Metal.MTLDepthStencilDescriptor.alloc().init()
        sh_d.setDepthCompareFunction_(Metal.MTLCompareFunctionLessEqual)
        sh_d.setDepthWriteEnabled_(True)
        self.shadow_depth_state = self.device.newDepthStencilStateWithDescriptor_(sh_d)

        s_desc = Metal.MTLSamplerDescriptor.alloc().init()
        s_desc.setSAddressMode_(Metal.MTLSamplerAddressModeClampToEdge)
        s_desc.setTAddressMode_(Metal.MTLSamplerAddressModeClampToEdge)
        s_desc.setMinFilter_(Metal.MTLSamplerMinMagFilterLinear)
        s_desc.setMagFilter_(Metal.MTLSamplerMinMagFilterLinear)
        self.shadow_sampler = self.device.newSamplerStateWithDescriptor_(s_desc)

        sky_lib = self._compile_lib(SKY_SHADER_SRC)
        sky_desc = Metal.MTLRenderPipelineDescriptor.alloc().init()
        sky_desc.setVertexFunction_(sky_lib.newFunctionWithName_("skyVertex"))
        sky_desc.setFragmentFunction_(sky_lib.newFunctionWithName_("skyFragment"))
        sky_desc.colorAttachments().objectAtIndexedSubscript_(0).setPixelFormat_(Metal.MTLPixelFormatBGRA8Unorm_sRGB)
        sky_desc.setDepthAttachmentPixelFormat_(Metal.MTLPixelFormatDepth32Float)
        self.sky_pso, err = self.device.newRenderPipelineStateWithDescriptor_error_(sky_desc, None)
        if self.sky_pso is None:
            raise RuntimeError(f"Sky PSO error: {err}")

        sky_d = Metal.MTLDepthStencilDescriptor.alloc().init()
        sky_d.setDepthCompareFunction_(Metal.MTLCompareFunctionAlways)
        sky_d.setDepthWriteEnabled_(False)
        self.sky_depth_state = self.device.newDepthStencilStateWithDescriptor_(sky_d)

    def _make_buf(self, arr: np.ndarray):
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        return self.device.newBufferWithBytes_length_options_(raw, len(raw), self.Metal.MTLResourceStorageModeShared)

    def _build_buffers(self) -> None:
        hm = self.height_map
        self.pos_buf = self._make_buf(hm.positions)
        self.col_buf = self._make_buf(hm.colors)
        self.nrm_buf = self._make_buf(hm.normals)
        self.tan_buf = self._make_buf(hm.tangents)
        self.bit_buf = self._make_buf(hm.bitangents)
        self.sky_vbuf = self._make_buf(SKYBOX_VERTICES)

    def _build_skybox(self) -> None:
        Metal = self.Metal
        assets_dir = Path(__file__).resolve().parent / "assets"
        faces = ["px2.jpeg", "nx2.jpeg", "py2.jpeg", "ny2.jpeg", "pz2.jpeg", "nz2.jpeg"]
        imgs = [Image.open(assets_dir / f).convert("RGBA") for f in faces]
        w, h = imgs[0].size
        c_desc = Metal.MTLTextureDescriptor.textureCubeDescriptorWithPixelFormat_size_mipmapped_(
            Metal.MTLPixelFormatRGBA8Unorm, w, False
        )
        c_desc.setUsage_(Metal.MTLTextureUsageShaderRead)
        self.sky_tex = self.device.newTextureWithDescriptor_(c_desc)
        region = Metal.MTLRegionMake2D(0, 0, w, h)
        for idx, im in enumerate(imgs):
            if im.size != (w, h):
                im = im.resize((w, h))
            raw = im.tobytes()
            self.sky_tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage_(
                region, 0, idx, raw, w * 4, w * h * 4
            )

    def step_controls(self, dt: float = 1.0 / 60.0) -> None:
        move_amt = 6.0 * dt
        rot_amt = 28.0 * dt
        kd = self.keys_down
        if "w" in kd:
            self.camera.move_forward(move_amt)
        if "s" in kd:
            self.camera.move_backward(move_amt)
        if "a" in kd:
            self.camera.move_left(move_amt)
        if "d" in kd:
            self.camera.move_right(move_amt)
        if "e" in kd:
            self.camera.move_up(move_amt)
        if "q" in kd:
            self.camera.move_down(move_amt)
        if "z" in kd or "left" in kd:
            self.camera.yaw(rot_amt)
        if "c" in kd or "right" in kd:
            self.camera.yaw(-rot_amt)
        if "up" in kd:
            self.camera.pitch(rot_amt * 0.7)
        if "down" in kd:
            self.camera.pitch(-rot_amt * 0.7)
        if self.walk_grounded:
            self.camera.clamp_above_terrain(self.height_map, eye_height=1.45)

    def render_pass_into_descriptor(self, cmd, rpd, width_px: float, height_px: float) -> None:
        Metal = self.Metal
        ortho_half = self.height_map.width * 0.5
        light_view = look_at_matrix(self.light_pos, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        light_proj = make_orthographic_matrix(-ortho_half, ortho_half, -ortho_half, ortho_half, 20.0, 500.0)
        light_vp = col_major_mul(light_proj, light_view)

        # 1. Shadow depth pass
        sh_rpd = Metal.MTLRenderPassDescriptor.renderPassDescriptor()
        sh_att = sh_rpd.depthAttachment()
        sh_att.setTexture_(self.shadow_tex)
        sh_att.setLoadAction_(Metal.MTLLoadActionClear)
        sh_att.setStoreAction_(Metal.MTLStoreActionStore)
        sh_att.setClearDepth_(1.0)
        sh_enc = cmd.renderCommandEncoderWithDescriptor_(sh_rpd)
        sh_enc.setRenderPipelineState_(self.shadow_pso)
        sh_enc.setDepthStencilState_(self.shadow_depth_state)
        sh_enc.setDepthBias_slopeScale_clamp_(2.0, 4.0, 0.01)
        sh_enc.setCullMode_(Metal.MTLCullModeNone)
        lvp_bytes = light_vp.tobytes()
        sh_enc.setVertexBuffer_offset_atIndex_(self.pos_buf, 0, 0)
        sh_enc.setVertexBytes_length_atIndex_(lvp_bytes, len(lvp_bytes), 1)
        sh_enc.drawPrimitives_vertexStart_vertexCount_(Metal.MTLPrimitiveTypeTriangle, 0, self.height_map.get_num_vertices())
        sh_enc.endEncoding()

        # 2. Main skybox + bump-mapped terrain pass
        aspect = float(width_px) / max(1.0, float(height_px))
        vmat = self.camera.get_view_matrix()
        f_bytes = pack_frame_data(vmat, self.camera.get_position(), aspect, light_vp, self.light_dir, 65.0)

        enc = cmd.renderCommandEncoderWithDescriptor_(rpd)
        enc.setRenderPipelineState_(self.sky_pso)
        enc.setDepthStencilState_(self.sky_depth_state)
        enc.setFrontFacingWinding_(Metal.MTLWindingCounterClockwise)
        enc.setCullMode_(Metal.MTLCullModeNone)
        sky_u = vmat.tobytes() + struct.pack("<4f", aspect, 65.0, 0.0, 0.0)
        enc.setVertexBuffer_offset_atIndex_(self.sky_vbuf, 0, 0)
        enc.setVertexBytes_length_atIndex_(sky_u, len(sky_u), 1)
        enc.setFragmentTexture_atIndex_(self.sky_tex, 0)
        enc.drawPrimitives_vertexStart_vertexCount_(Metal.MTLPrimitiveTypeTriangle, 0, 36)

        enc.setRenderPipelineState_(self.terrain_pso)
        enc.setDepthStencilState_(self.depth_state)
        enc.setFrontFacingWinding_(Metal.MTLWindingCounterClockwise)
        enc.setCullMode_(Metal.MTLCullModeBack)
        enc.setVertexBuffer_offset_atIndex_(self.pos_buf, 0, 0)
        enc.setVertexBuffer_offset_atIndex_(self.col_buf, 0, 1)
        enc.setVertexBuffer_offset_atIndex_(self.nrm_buf, 0, 2)
        enc.setVertexBuffer_offset_atIndex_(self.tan_buf, 0, 3)
        enc.setVertexBuffer_offset_atIndex_(self.bit_buf, 0, 4)
        enc.setVertexBytes_length_atIndex_(f_bytes, len(f_bytes), 5)
        enc.setFragmentBytes_length_atIndex_(f_bytes, len(f_bytes), 0)
        enc.setFragmentTexture_atIndex_(self.shadow_tex, 1)
        enc.setFragmentSamplerState_atIndex_(self.shadow_sampler, 1)
        enc.drawPrimitives_vertexStart_vertexCount_(Metal.MTLPrimitiveTypeTriangle, 0, self.height_map.get_num_vertices())
        enc.endEncoding()

    def render_offscreen_rgba(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Render a full shadow-mapped Metal GPU frame offscreen and return `(H, W, 4)` uint8 RGBA."""
        Metal = self.Metal
        c_desc = Metal.MTLTextureDescriptor.texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            Metal.MTLPixelFormatBGRA8Unorm_sRGB, int(width), int(height), False
        )
        c_desc.setUsage_(Metal.MTLTextureUsageRenderTarget | Metal.MTLTextureUsageShaderRead)
        c_desc.setStorageMode_(Metal.MTLStorageModeShared)
        col_tex = self.device.newTextureWithDescriptor_(c_desc)

        d_desc = Metal.MTLTextureDescriptor.texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            Metal.MTLPixelFormatDepth32Float, int(width), int(height), False
        )
        d_desc.setUsage_(Metal.MTLTextureUsageRenderTarget)
        d_desc.setStorageMode_(Metal.MTLStorageModePrivate)
        dep_tex = self.device.newTextureWithDescriptor_(d_desc)

        rpd = Metal.MTLRenderPassDescriptor.renderPassDescriptor()
        ca = rpd.colorAttachments().objectAtIndexedSubscript_(0)
        ca.setTexture_(col_tex)
        ca.setLoadAction_(Metal.MTLLoadActionClear)
        ca.setStoreAction_(Metal.MTLStoreActionStore)
        ca.setClearColor_(Metal.MTLClearColorMake(1.0, 0.0, 1.0, 1.0))  # bright magenta sentinel if any sky triangle ever leaks!
        da = rpd.depthAttachment()
        da.setTexture_(dep_tex)
        da.setLoadAction_(Metal.MTLLoadActionClear)
        da.setStoreAction_(Metal.MTLStoreActionDontCare)
        da.setClearDepth_(1.0)

        cmd = self.command_queue.commandBuffer()
        self.render_pass_into_descriptor(cmd, rpd, float(width), float(height))
        cmd.commit()
        cmd.waitUntilCompleted()

        buf = bytearray(int(width) * int(height) * 4)
        region = Metal.MTLRegionMake2D(0, 0, int(width), int(height))
        col_tex.getBytes_bytesPerRow_fromRegion_mipmapLevel_(buf, int(width) * 4, region, 0)
        bgra = np.frombuffer(buf, dtype=np.uint8).reshape(int(height), int(width), 4)
        return bgra[..., [2, 1, 0, 3]].copy()

    def draw_into_mtk_view(self, mtk_view) -> None:
        self.step_controls(1.0 / 60.0)
        rpd = mtk_view.currentRenderPassDescriptor()
        drawable = mtk_view.currentDrawable()
        if rpd is None or drawable is None:
            return
        ds_size = mtk_view.drawableSize()
        cmd = self.command_queue.commandBuffer()
        self.render_pass_into_descriptor(cmd, rpd, float(ds_size.width), float(ds_size.height))
        cmd.presentDrawable_(drawable)
        cmd.commit()


def run_desktop_app(samples: int = 300, width: float = 300.0, walk: bool = False) -> int:
    """Launch native 60 FPS macOS Cocoa + MetalKit window."""
    import AppKit
    import Metal
    import objc

    mtk_ns: dict = {}
    objc.loadBundle("MetalKit", mtk_ns, bundle_path="/System/Library/Frameworks/MetalKit.framework")
    MTKView = objc.lookUpClass("MTKView")

    renderer = MetalHeightMapRenderer(samples=samples, width=width)
    renderer.walk_grounded = bool(walk)

    KEYCODE_MAP = {
        13: "w", 1: "s", 0: "a", 2: "d", 14: "e", 12: "q", 6: "z", 8: "c",
        126: "up", 125: "down", 123: "left", 124: "right",
    }

    class InteractiveMTKView(MTKView):  # type: ignore[misc,valid-type]
        def acceptsFirstResponder(self) -> bool:
            return True

        def keyDown_(self, event) -> None:
            code = int(event.keyCode())
            if code == 3:  # 'F' toggles grounded walk vs free flight
                renderer.walk_grounded = not renderer.walk_grounded
                return
            k = KEYCODE_MAP.get(code)
            if k:
                renderer.keys_down.add(k)

        def keyUp_(self, event) -> None:
            k = KEYCODE_MAP.get(int(event.keyCode()))
            if k:
                renderer.keys_down.discard(k)

        def drawRect_(self, rect) -> None:
            renderer.draw_into_mtk_view(self)

    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)

    frame = AppKit.NSMakeRect(100.0, 100.0, 820.0, 720.0)
    style = (
        AppKit.NSWindowStyleMaskTitled
        | AppKit.NSWindowStyleMaskClosable
        | AppKit.NSWindowStyleMaskResizable
        | AppKit.NSWindowStyleMaskMiniaturizable
    )
    window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        frame, style, AppKit.NSBackingStoreBuffered, False
    )
    window.setTitle_("HeightMap (Pure Python + Apple Metal · WASD/QE/ZC/Arrows · F=Walk)")

    view = InteractiveMTKView.alloc().initWithFrame_device_(frame, renderer.device)
    view.setColorPixelFormat_(Metal.MTLPixelFormatBGRA8Unorm_sRGB)
    view.setDepthStencilPixelFormat_(Metal.MTLPixelFormatDepth32Float)
    view.setClearColor_(Metal.MTLClearColorMake(0.05, 0.08, 0.12, 1.0))
    view.setPreferredFramesPerSecond_(60)
    view.setPaused_(False)
    view.setEnableSetNeedsDisplay_(False)

    window.setContentView_(view)
    window.makeFirstResponder_(view)
    window.makeKeyAndOrderFront_(None)
    app.activateIgnoringOtherApps_(True)
    app.run()
    return 0
