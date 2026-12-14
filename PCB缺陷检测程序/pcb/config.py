"""参数集中配置。

论文中的“参数实验法”（阈值 / 形态学结构元素 / 面积过滤 / 配准方式）
全部通过本文件暴露，便于做对比实验与复现。
"""

from dataclasses import dataclass, asdict, replace
from typing import Any, Dict


@dataclass
class PreprocessConfig:
    """模块一（前半）：预处理参数。"""

    bilateral_d: int = 5                 # 双边滤波邻域直径
    bilateral_sigma_color: float = 30.0  # 值域 sigma
    bilateral_sigma_space: float = 30.0  # 空域 sigma
    illum_enable: bool = True            # 是否做光照（平场）校正
    illum_sigma_ratio: float = 0.06      # 背景照度估计 sigma = ratio * max(H, W)


@dataclass
class RegisterConfig:
    """模块一（后半）：配准参数。"""

    ecc_max_iter: int = 200              # ECC 迭代上限
    ecc_eps: float = 1e-6                # ECC 收敛阈值
    ecc_gauss_win: int = 5               # ECC 高斯平滑窗口
    orb_features: int = 2000             # ORB 特征点数上限
    orb_min_matches: int = 12            # ORB 有效匹配数下限
    ransac_thresh: float = 3.0           # 单应矩阵 RANSAC 阈值
    border_margin: int = 6               # 配准后丢弃的边界无效带（像素）


@dataclass
class ExtractConfig:
    """模块二：差分与形态学参数。"""

    diff_blur_ksize: int = 5             # 差分图平滑核（抑制噪声）
    threshold_mode: str = "otsu"         # otsu | adaptive
    threshold_floor: int = 20            # 阈值下限（防止 Otsu 在近零差分图上过分割）
    adaptive_block: int = 31             # 自适应阈值窗口（奇数）
    adaptive_c: int = -8                 # 自适应阈值常数
    open_ksize: int = 3                  # 开运算核（去细小噪声）
    open_iters: int = 1
    close_ksize: int = 5                 # 闭运算核（填补断裂、平滑轮廓）
    close_iters: int = 2
    min_area: int = 12                   # 连通域最小面积（像素）
    edge_tolerance_px: int = 2           # 配准容差门：±k 像素的错位视为正常（0=关闭）


@dataclass
class ClassifyConfig:
    """模块三（前半）：特征与分类规则参数。"""

    ref_conductor_thresh: int = 110      # 参考图导体二值化阈值（导体=白）
    ref_blur_ksize: int = 5              # 参考图二值化前平滑
    ring_radius: int = 4                 # 环带 / 端部延伸半径（像素）

    hole_circularity_min: float = 0.60   # 针孔：圆形度下限
    hole_ring_ratio_min: float = 0.85    # 针孔：四周被导体包围的比例
    hole_overlap_min: float = 0.75       # 针孔：与参考导体重合比例下限
    hole_aspect_max: float = 1.50        # 针孔：长宽比上限
    hole_area_max: int = 400             # 针孔：面积上限

    break_overlap_min: float = 0.55      # 断路：位于原导体之上的比例
    break_aspect_min: float = 1.50       # 断路：细长程度（仅作报告，不参与判定）
    break_penetration_min: float = 0.75  # 断路：贯穿度——缺陷在导体内的深度 / 该导体脊线深度

    short_overlap_max: float = 0.55      # 短路：位于间隙（非导体）上
    short_aspect_min: float = 1.50       # 短路：细长程度
    short_end_touch: int = 2             # 短路：长轴两端均搭在导体上

    spur_area_max: int = 130             # 毛刺：面积上限
    spur_overlap_max: float = 0.60       # 毛刺：大部分在导体外

    residue_overlap_max: float = 0.35    # 残铜：完全不接触导体


@dataclass
class PostprocessConfig:
    """模块三（后半）：后处理参数。"""

    min_area: int = 12        # 面积过滤下限
    max_area_ratio: float = 0.05   # 面积过滤上限（占整图比例）
    iou_merge: float = 0.35   # 重叠合并的 IoU 阈值
    pad_touching: bool = True  # 与图幅边界大面积相连的区域标记为疑似边缘伪影


@dataclass
class PhotoConfig:
    """真实照片（非二值化数据集图）专用参数。

    程序按图像直方图自动判断「照片 / 二值图」：照片走本组参数与自适应导体阈值，
    二值图（如 DeepPCB）完全保持原有参数，保证论文已有指标可复现。
    """

    enabled: bool = True             # 自动识别照片并启用本组参数
    conductor_otsu: bool = True      # 导体阈值改为每张图 Otsu 自适应（替代固定 110）
    min_area: int = 24               # 照片模式最小面积（抑制纹理噪点；0=沿用后处理配置）
    open_ksize: int = 0              # 照片模式开运算核覆盖（0=沿用 extract.open_ksize）
    contrast_min: float = 0.45       # 差分强度比下限：低于此值判为纹理/光照残差（0=不过滤）
    background_mask: bool = True     # 用背景（低饱和、与边界连通的大片区域）掩膜排除板外差异


@dataclass
class Config:
    """总配置。"""

    preprocess: PreprocessConfig = None
    register: RegisterConfig = None
    extract: ExtractConfig = None
    classify: ClassifyConfig = None
    postprocess: PostprocessConfig = None
    photo: PhotoConfig = None
    eval_iou_thresh: float = 0.3      # 评估用 IoU 阈值（DeepPCB 官方基准取 0.33）
    eval_require_type: bool = True    # 评估是否要求类别一致（False 时只评定位）
    save_debug: bool = True   # 保存中间过程图（论文插图用）
    save_result: bool = True

    def __post_init__(self) -> None:
        self.preprocess = self.preprocess or PreprocessConfig()
        self.register = self.register or RegisterConfig()
        self.extract = self.extract or ExtractConfig()
        self.classify = self.classify or ClassifyConfig()
        self.postprocess = self.postprocess or PostprocessConfig()
        self.photo = self.photo or PhotoConfig()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preprocess": asdict(self.preprocess),
            "register": asdict(self.register),
            "extract": asdict(self.extract),
            "classify": asdict(self.classify),
            "postprocess": asdict(self.postprocess),
            "photo": asdict(self.photo),
            "eval_iou_thresh": self.eval_iou_thresh,
            "eval_require_type": self.eval_require_type,
            "save_debug": self.save_debug,
            "save_result": self.save_result,
        }

    def override(self, **kwargs: Any) -> "Config":
        """按 --key=value 覆盖参数：支持 'extract.min_area' 点路径与顶层键（如 eval_iou_thresh）。"""
        for dotted, value in kwargs.items():
            if "." not in dotted:
                if hasattr(self, dotted) and not isinstance(getattr(self, dotted), (dict, list)):
                    cur_top = getattr(self, dotted)
                    try:
                        if isinstance(cur_top, bool):
                            setattr(self, dotted, str(value).lower() in ("1", "true", "yes", "on"))
                        elif isinstance(cur_top, int):
                            setattr(self, dotted, int(float(value)))
                        elif isinstance(cur_top, float):
                            setattr(self, dotted, float(value))
                        else:
                            setattr(self, dotted, value)
                    except (TypeError, ValueError):
                        pass
                continue
            section, name = dotted.split(".", 1)
            sub = getattr(self, section, None)
            if sub is None or not hasattr(sub, name):
                continue
            cur = getattr(sub, name)
            try:
                if isinstance(cur, bool):
                    cast: Any = str(value).lower() in ("1", "true", "yes", "on")
                elif isinstance(cur, int):
                    cast = int(float(value))
                elif isinstance(cur, float):
                    cast = float(value)
                else:
                    cast = value
            except (TypeError, ValueError):
                continue
            setattr(self, section, replace(sub, **{name: cast}))
        return self


def default_config() -> Config:
    return Config()
