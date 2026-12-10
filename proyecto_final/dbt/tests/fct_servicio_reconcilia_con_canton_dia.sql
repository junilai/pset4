with esperado as (
    select cod_canton, fecha, lower(substr(columna, 3)) as servicio_id, n_por_servicio as n_emergencias
    from {{ ref('fct_emergencias_canton_dia') }}
    unpivot(n_por_servicio for columna in (
        n_seguridad_ciudadana, n_gestion_sanitaria, n_transito_movilidad,
        n_servicios_municipales, n_gestion_siniestros, n_servicio_militar,
        n_gestion_riesgos, n_sin_servicio
    ))
    where n_por_servicio > 0
)
select
    coalesce(e.cod_canton, a.cod_canton) as cod_canton,
    coalesce(e.fecha, a.fecha) as fecha,
    coalesce(e.servicio_id, a.servicio_id) as servicio_id,
    e.n_emergencias as conteo_esperado,
    a.n_emergencias as conteo_observado
from esperado e
full outer join {{ ref('fct_emergencias_canton_dia_servicio') }} a
    on e.cod_canton = a.cod_canton
    and e.fecha = a.fecha
    and e.servicio_id = a.servicio_id
where e.n_emergencias is distinct from a.n_emergencias
