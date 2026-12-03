-- Grano analítico: cantón × fecha × servicio con al menos una emergencia.
select
    e.cod_canton,
    e.fecha,
    s.servicio_id,
    count(*) as n_emergencias
from {{ ref('emergencias') }} e
left join {{ ref('dim_servicio') }} s
    on e.servicio is not distinct from s.servicio_fuente
where e.es_ubicacion_valida
group by e.cod_canton, e.fecha, s.servicio_id
