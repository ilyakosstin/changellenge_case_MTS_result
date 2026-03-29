from tags_data import simplify_tag_a, simplify_tag_b

# Итоговые упрощенные теги
# ['recr', 'gov', 'trans', 'biz', 'liv', 'com', 'soc', 'cult', 'unknown', 'prom']
common_tags = list(set(simplify_tag_a.values()))

# Получить массив тегов из таблицы А
def extract_gdf_a_tags(s):
    return [el.lower() for el in eval(s) if el is not None]

# Маска для бинарного столбца тега
def is_ct(ct):
    return f'is_{ct}'

# Маска для массива
def is_ct_arr(ct_arr):
    return [is_ct(cti) for cti in ct_arr]

# Добавить в таблицу бинарные столбцы всех упрощенных тегов
def extend_obj_bin_tag_columns(df, tag_lists):
    df = df.copy()
    
    for ct in common_tags:
        df[is_ct(ct)] = tag_lists.apply(lambda x: ct in x)

    return df

# Найти, какие уникальные теги в целом встречались
# у объектов этой таблицы
def collect_unique_tags(binary_df):
    tags = set()
    for i, row in binary_df.iterrows():
        for ct in common_tags:
            if row[is_ct(ct)]:
                tags.add(ct)
    return tags

# Привести все теги в таблице к упрощенному виду, а затем
# для каждого из упрощенных тегов создать свой бинарный столбец,
# равный True, если объект содержит данный тэг.
def simplify_tags(gdf_a, gdf_b):
    gdf_a['common_tags'] = gdf_a['tags'].apply(extract_gdf_a_tags).apply(lambda tags: list(map(lambda t: simplify_tag_a[t], tags)))
    gdf_b['common_tag'] = gdf_b['purpose_of_building'].apply(lambda x: simplify_tag_b[x])

    gdf_a = extend_obj_bin_tag_columns(gdf_a, gdf_a['common_tags'])
    gdf_b = extend_obj_bin_tag_columns(gdf_b, gdf_b['common_tag'].apply(lambda x: [x]))

    # удалим ненужные столбцы
    gdf_a.drop(['tags', 'common_tags'], axis=1, inplace=True)
    gdf_b.drop(['purpose_of_building', 'common_tag'], axis=1, inplace=True)

    return gdf_a, gdf_b
