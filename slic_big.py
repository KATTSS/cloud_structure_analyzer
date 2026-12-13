"""Контуры цветовых областей и расстояния между облаками на RGB-кадре."""

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from skimage.color import lab2rgb, rgb2lab
from skimage.filters import threshold_otsu
from skimage.segmentation import slic


@dataclass
class Region:
    area_px: int
    contours: list[np.ndarray]
    parents: list[int]
    boundary_xy: np.ndarray


@dataclass
class Analysis:
    segments: np.ndarray
    object_map: np.ndarray
    cloud_map: np.ndarray
    objects: dict[int, Region]
    clouds: dict[int, Region]
    color_threshold: float | None
    cloud_threshold: float | None
    cloud_distances: list[dict]
    mean_cloud_distance_px: float | None


def read_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Не удалось прочитать изображение {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def superpixel_features(rgb, n_segments, compactness):
    segments = slic(
        rgb, n_segments=n_segments, compactness=compactness,
        channel_axis=-1, convert2lab=True, start_label=1,
    )
    labels, inverse = np.unique(segments, return_inverse=True)
    # Используем плотные индексы, даже если SLIC оставил пропуски в метках.
    segments = inverse.reshape(segments.shape) + 1
    lab = rgb2lab(rgb).reshape(-1, 3)
    order = np.argsort(segments.ravel(), kind="stable")
    groups = np.split(lab[order], np.cumsum(np.bincount(segments.ravel())[1:])[:-1])
    features = np.zeros((len(labels) + 1, 3))
    for index, pixels in enumerate(groups, start=1):
        features[index, 0] = np.percentile(pixels[:, 0], 70)
        features[index, 1:] = pixels[:, 1:].mean(axis=0)
    return segments, features


def create_pixels(img_file: str):
    """Возвращает исходную тройку с контрастом, метками SLIC и признаками Lab."""
    segments, features = superpixel_features(read_rgb(img_file), 200, 0.1)
    lightness = rgb2lab(lab2rgb(features[segments]))[..., 0]
    differences = []
    for first, second in (
        (np.s_[:, :-1], np.s_[:, 1:]),
        (np.s_[:-1, :], np.s_[1:, :]),
        (np.s_[:-1, :-1], np.s_[1:, 1:]),
        (np.s_[:-1, 1:], np.s_[1:, :-1]),
    ):
        border = segments[first] != segments[second]
        differences.append(np.abs(lightness[first] - lightness[second])[border])
    differences = np.concatenate(differences)
    contrast = float(differences.mean()) if differences.size else np.nan
    return contrast, segments, tuple(features.T)


def build_superpixel_adjacency(segments):
    """Возвращает пары суперпикселей, у которых есть общая сторона."""
    edges = []
    for first, second in (
        (segments[:, :-1], segments[:, 1:]),
        (segments[:-1, :], segments[1:, :]),
    ):
        border = first != second
        edges.append(np.column_stack((first[border], second[border])))
    return np.unique(np.sort(np.concatenate(edges), axis=1), axis=0)


def merge_superpixels(segments, features):
    """Объединяет смежные группы с ограничением на их цветовой разброс."""
    edges = build_superpixel_adjacency(segments)
    if not len(edges):
        return np.arange(len(features), dtype=np.int32), None

    color_distances = cdist(features, features)
    weights = color_distances[edges[:, 0], edges[:, 1]]
    if np.allclose(weights, weights[0], rtol=0, atol=1e-9):
        # При одинаковых ненулевых весах граф не выделяет более похожих соседей.
        threshold = 0.0
    else:
        bins = 256
        # Otsu возвращает центр бина. Граница бина включает его реальные веса.
        threshold = float(threshold_otsu(weights, nbins=bins) + np.ptp(weights) / (2 * bins))

    limit = threshold + 1e-9
    group_of = np.arange(len(features), dtype=np.int32)
    members = {label: [label] for label in range(1, len(features))}
    for index in np.argsort(weights, kind="stable"):
        if weights[index] > limit:
            break
        left, right = group_of[edges[index]]
        if left == right:
            continue
        if color_distances[np.ix_(members[left], members[right])].max() <= limit:
            # Меньшая метка остаётся представителем группы.
            keep, remove = sorted((left, right))
            moved = members.pop(remove)
            members[keep].extend(moved)
            group_of[moved] = keep

    _, mapping = np.unique(group_of, return_inverse=True)
    return mapping.astype(np.int32), threshold


def bsat_mask(rgb, background_fraction):
    """Оценивает облачные пиксели по цветовому остатку после вычитания фона."""
    red = rgb[..., 0].astype(np.float32)
    blue = rgb[..., 2].astype(np.float32)
    channel_sum = red + blue
    feature = np.divide(
        red - blue, channel_sum, out=np.zeros_like(red), where=channel_sum > 0,
    )
    short_side = min(feature.shape)
    size = min(max(3, round(background_fraction * short_side) | 1),
               (short_side - 1) // 2 * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2*size, size))
    residual = feature - cv2.morphologyEx(feature, cv2.MORPH_OPEN, kernel)
    threshold = float(threshold_otsu(residual))
    return residual > threshold, threshold


def extract_regions(label_map):
    """Извлекает внешние контуры, отверстия и все граничные пиксели областей."""
    regions = {}
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for label, bounds in enumerate(find_objects(label_map), start=1):
        if bounds is None:
            continue
        rows, cols = bounds
        mask = (label_map[bounds] == label).astype(np.uint8)
        offset = (cols.start, rows.start)
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE, offset=offset,
        )
        eroded = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        y, x = np.nonzero(mask != eroded)
        boundary = np.column_stack((x + cols.start, y + rows.start))
        regions[label] = Region(
            area_px=int(mask.sum()),
            contours=list(contours),
            parents=hierarchy[0, :, 3].tolist(),
            boundary_xy=boundary,
        )
    return regions



def measure_cloud_distances(clouds, image_shape=None):
    """Вычисляет симметричные расстояния между границами облаков."""

    trees = {
        label: cKDTree(region.boundary_xy)
        for label, region in clouds.items()
    }

    pairs = []

    for first, second in combinations(clouds, 2):

        forward = trees[second].query(
            clouds[first].boundary_xy
        )[0]

        backward = trees[first].query(
            clouds[second].boundary_xy
        )[0]

        mean_distance = (
            forward.mean() + backward.mean()
        ) / 2

        min_distance = min(
            forward.min(),
            backward.min()
        )
        pair = {
            "cloud_ids": [first, second],
            "mean_px": float(mean_distance),
            "min_px": float(min_distance),
            "boundary_points": [
                len(clouds[first].boundary_xy),
                len(clouds[second].boundary_xy)
            ]
        }
        if image_shape is not None:
            height, width = image_shape[:2]
            pair["mean_normalized"] = float(mean_distance / np.hypot(width, height))
        pairs.append(pair)

    mean = (
        float(np.mean([p["mean_px"] for p in pairs]))
        if pairs else None
    )

    return pairs, mean



def analyze_image(
    rgb, *, n_segments=200, compactness=1.0, min_cloud_area=1,
    background_fraction=0.25, cloud_mask=None,
):
    """Строит карты и контуры объектов и облаков для RGB-кадра uint8."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.uint8:
        raise ValueError("Ожидается непустое RGB-изображение uint8.")
    if n_segments < 1 or not np.isfinite(compactness) or compactness <= 0:
        raise ValueError("Число суперпикселей и compactness должны быть положительными.")
    if min_cloud_area < 1 or not 0 < background_fraction <= 1:
        raise ValueError("min_cloud_area ≥ 1, background_fraction в интервале (0, 1].")

    segments, features = superpixel_features(rgb, n_segments, compactness)
    mapping, color_threshold = merge_superpixels(segments, features)
    object_map = mapping[segments]
    objects = extract_regions(object_map)

    cloud_threshold = None
    if cloud_mask is None:
        cloud_mask, cloud_threshold = bsat_mask(rgb, background_fraction)
    else:
        cloud_mask = np.asarray(cloud_mask, dtype=bool)
        if cloud_mask.shape != object_map.shape:
            raise ValueError("Размер облачной маски должен совпадать с размером кадра.")

    areas = np.bincount(object_map.ravel())
    cloud_votes = np.bincount(object_map[cloud_mask], minlength=len(areas))
    cloud_objects = 2 * cloud_votes > areas
    _, cloud_map = cv2.connectedComponents(cloud_objects[object_map].astype(np.uint8),
                                          connectivity=4)
    keep = np.bincount(cloud_map.ravel()) >= min_cloud_area
    keep[0] = False
    cloud_ids = np.where(keep, np.cumsum(keep, dtype=np.int32), 0)
    cloud_map = cloud_ids[cloud_map]
    clouds = extract_regions(cloud_map)
    distances, mean = measure_cloud_distances(clouds, rgb.shape)
    return Analysis(segments, object_map, cloud_map, objects, clouds, color_threshold,
                    cloud_threshold, distances, mean)


def write_results(output_dir, rgb, result):
    output_dir.mkdir(parents=True, exist_ok=True)
    cloud_cover = calculate_cloud_cover(result.cloud_map)
    report = {
        "image_shape": list(rgb.shape[:2]),
        "color_threshold_delta_e76": result.color_threshold,
        "cloud_threshold": result.cloud_threshold,
        "cloud_distances": result.cloud_distances,
        "mean_cloud_distance_px": result.mean_cloud_distance_px,
        "cloud_cover": cloud_cover,
    }
    for name, regions, color in (
        ("objects", result.objects, (0, 220, 255)),
        ("clouds", result.clouds, (0, 255, 0)),
    ):
        overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        report[name] = {}
        for label, region in regions.items():
            cv2.drawContours(overlay, region.contours, -1, color, 1)
            report[name][label] = {
                "area_px": region.area_px,
                "contours_xy": [points.reshape(-1, 2).tolist() for points in region.contours],
                "contour_parents": region.parents,
            }
        path = output_dir / f"{name}.png"
        if not cv2.imwrite(str(path), overlay):
            raise OSError(f"Не удалось сохранить {path}")
    (output_dir / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
    )


def calculate_cloud_cover(cloud_map):
    """
    Рассчитывает процент облачности и балльность
    по шкале от 0 до 8 октантов.
    Нулевые метки cloud_map — небо,
    ненулевые — облака.
    """
    total_pixels = cloud_map.size
    cloud_pixels = np.count_nonzero(cloud_map)

    fraction = cloud_pixels / total_pixels
    percent = fraction * 100

    oktas = int(np.floor(fraction * 8 + 0.5))

    if cloud_pixels > 0 and oktas == 0:
        oktas = 1

    if cloud_pixels < total_pixels and oktas == 8:
        oktas = 7

    return {
        "cloud_pixels": int(cloud_pixels),
        "total_pixels": int(total_pixels),
        "cloud_fraction": float(fraction),
        "cloud_percent": float(percent),
        "cloud_oktas": oktas
    }



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="путь к RGB-кадру")
    parser.add_argument("--output", type=Path, help="каталог для PNG и JSON")
    parser.add_argument("--n-segments", type=int, default=200,
                        help="примерное число начальных суперпикселей SLIC")
    parser.add_argument("--compactness", type=float, default=1.0)
    parser.add_argument("--min-cloud-area", type=int, default=1, help="минимальная площадь в пикселях")
    parser.add_argument("--background-fraction", type=float, default=0.25,
                        help="доля короткой стороны кадра для окна оценки фона BSAT")
    parser.add_argument("--cloud-mask", type=Path, help="готовая маска, ненулевые пиксели — облака")
    args = parser.parse_args()
    output = args.output or args.image.with_name(f"{args.image.stem}_analysis")
    try:
        rgb = read_rgb(args.image)
        mask = None
        if args.cloud_mask is not None:
            mask = cv2.imread(str(args.cloud_mask), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Не удалось прочитать маску {args.cloud_mask}")
        result = analyze_image(
            rgb, n_segments=args.n_segments, compactness=args.compactness,
            min_cloud_area=args.min_cloud_area, background_fraction=args.background_fraction,
            cloud_mask=mask,
        )
        write_results(output, rgb, result)
    except (ValueError, OSError, cv2.error) as exc:
        parser.error(str(exc))
    mean = result.mean_cloud_distance_px
    mean_text = f"{mean:.2f} пикс." if mean is not None else "меньше двух групп"
    print(f"Объектов {len(result.objects)}, облачных групп {len(result.clouds)}.")
    print(f"Среднее расстояние между облачными группами — {mean_text}")
    print(f"Результаты сохранены в {output}")


if __name__ == "__main__":
    main()
