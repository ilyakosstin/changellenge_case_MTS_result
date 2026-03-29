from shapely import Point
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.strtree import STRtree
from tqdm import tqdm
import networkx as nx
from scipy.spatial import KDTree
from shapely.geometry import Point
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go


MTS_COLOR = '#F3000E'

# Площадь объединения фигур
def union(geometries):
    if len(geometries) == 0:
        return Point()
    
    base = geometries[0]

    for i in range(1, len(geometries)):
        base = base.union(geometries[i])

    return base

# Добавить к каждой строчке таблицы информацию о "компоненте", которому
# она соответствутет: ее номер, ее фигура, ее центроид,
# а также является ли объект единственным в компоненте
def add_component_features_to_gdf(gdf, components):
    comp_geom = [gdf.geometry.values[list(c)] for c in components]
    comp_unions = [union(comp) for comp in comp_geom]
    comp_centers = [u.centroid for u in comp_unions]

    component_idx = [0] * len(gdf)
    is_isolated = [False] * len(gdf)
    centroids = [None] * len(gdf)
    unions = [None] * len(gdf)

    for i, c in enumerate(components):
        for ci in list(c):
            component_idx[ci] = i
            is_isolated[ci] = len(c) == 1
            centroids[ci] = comp_centers[i]
            unions[ci] = comp_unions[i]

    gdf['component'] = component_idx
    gdf['is_isolated'] = is_isolated
    gdf['centroid'] = centroids
    gdf['union'] = unions

    return gdf

# Метрика Жаккарта между двумя объектами
def jacard(u1, u2):
    u = u1.union(u2).area
    if u == 0:
        return 0
    return u1.intersection(u2).area / u

# Сильное пересечение
def intersect_heavily(u1, u2, k=0.8):
    i = u1.intersection(u2).area

    if i == 0:
        return False

    return i / u1.area > k or i / u2.area > k

# Преобразование каждой геометрии в массиве в ее выпуклую оболочку
def to_convex(geom):
    return np.array(list(map(lambda g: g.convex_hull, geom)))

# Найти компоненты сильного пересечения
def get_heavy_intersection_components(geometries):
    return get_intersection_components(geometries, lambda u1, u2: intersect_heavily(u1, u2, 0.6))

# Найти компоненты пересечения с произвольной функцией отбора 
# (можно указать разные степени пересечения)
def get_intersection_components(geometries, intersect=None):
    tree = STRtree(geometries)

    if intersect is None:
        intersect = lambda u1, u2: u1.intersects(u2)
    
    edges = []

    for i, geom in enumerate(tqdm(geometries)):
        possible_idx = tree.query(geom)

        for idx in possible_idx:
            if idx > i:
                continue
            elif intersect(geometries[idx], geom):
                edges.append((int(idx), int(i)))

    G = nx.Graph()
    G.add_edges_from(edges)

    return list(nx.connected_components(G))

# [(x1, y1), (x2, y2)] -> [x1, x2], [y1, y2]
def tuple_pts_to_x_y(xy):
    return [np.array(i) for i in zip(*xy)]

def shapely_pts_to_tuples(pts):
    return [(pt.x, pt.y) for pt in pts]

def shapely_pts_to_x_y(pts):
    return tuple_pts_to_x_y(shapely_pts_to_tuples(pts))

# из индексов массива, состоящего из А и Б частей, выделить отдельно индексы для части А и для части Б
def decompose(lst, b_start):
    return list(filter(lambda x: x < b_start, lst)), [i - b_start for i in lst if i >= b_start]

# деление части плоскости на N^2 равных прямоугольников
# и определение каждой точки в соответствующий ей прямоугольник
def split_points_into_cells(points, N: int):
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]

    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    cell_width = (x_max - x_min) / N
    cell_height = (y_max - y_min) / N

    grid = [[[] for j in range(N)] for i in range(N)]

    for idx, (x, y) in enumerate(points):
        col = min(int((x - x_min) / cell_width), N - 1)
        row = min(int((y - y_min) / cell_height), N - 1)

        grid[row][col].append(idx)

    grid = grid[::-1]

    return grid

# поиск n ближайших соседей из target_points для каждой точки из query_points
def find_nearest_points_kdtree(query_points, target_points, n):
    target_arr = np.array(target_points)
    kdtree = KDTree(target_arr)
    distances, indices = kdtree.query(query_points, k=min(n, len(target_points)))
    
    if n == 1:
        distances = [distances]
        indices = [indices]
    
    results = []
    for i, (query_distances, query_indices) in enumerate(zip(distances, indices)):
        query_results = []

        for dist, idx in zip(query_distances, query_indices):
            target_point = Point(target_arr[idx])
            query_results.append((int(idx), float(dist)))
        
        results.append(query_results)
    
    return results

# по списку ближайших соседей и растояний до них 
# посчитать количество соседей в радиусе
def count_points_in_radius(nearest_points, pt_idx, r):
    for i, (_, dist) in enumerate(nearest_points[pt_idx]):
        if dist > r:
            return i - 1
    return len(nearest_points)

# рисование горизонтального barplot
def barh_sorted_df(labels, values, label_name, value_name, title, save_to=None, figsize=(5, 6)):
    df = pd.DataFrame({
        label_name: labels,
        value_name: values
    }).sort_values(value_name)

    plt.figure(figsize=figsize)
    plt.barh(df[label_name], df[value_name], color=MTS_COLOR)
    plt.title(title)
    if save_to is not None:
        plt.savefig(save_to)
    plt.show()


# получить таблицу с важностью признаков у XGBRegressor
def get_feature_importance_dataframe(model, feature_names, importance_type='weight'):
    """Return feature importance as sorted DataFrame."""
    
    if importance_type in ['weight', 'gain', 'cover']:
        importance = model.get_booster().get_score(importance_type=importance_type)
        
        # Fill missing features with 0
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': [importance.get(f, 0) for f in feature_names]
        })
    else:
        # Default feature_importances_
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        })
    
    return df.sort_values('importance', ascending=False)

# Построить график матрицы температур
def draw_temperature_matrix(matrix, temperature_name, title):
    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        z=matrix,
        colorscale='Spectral',
        colorbar=dict(title=temperature_name),
    ))


    fig.update_layout(
        title=title,
        width=800,
        height=600
    )
    fig.show()

# построить матрицу, содержащую какую-то статистику по высоте в секторе
def build_height_stats_matrix(points, height, reduce, K):
    cells = split_points_into_cells(points, K)

    return np.array([
        [reduce(height[cells[K - i - 1][j]]) for j in range(K)]
        for i in range(K)
    ])