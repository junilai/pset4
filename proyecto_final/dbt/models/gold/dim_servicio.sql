-- Catálogo estable de servicios. La fila sin servicio conserva incidentes sin clasificación.
select
    column1::varchar as servicio_id,
    column2::varchar as servicio,
    column3::varchar as servicio_fuente
from values
    ('seguridad_ciudadana', 'Seguridad Ciudadana', 'Seguridad Ciudadana'),
    ('gestion_sanitaria', 'Gestión Sanitaria', 'Gestión Sanitaria'),
    ('transito_movilidad', 'Tránsito y Movilidad', 'Tránsito y Movilidad'),
    ('servicios_municipales', 'Servicios Municipales', 'Servicios Municipales'),
    ('gestion_siniestros', 'Gestión de Siniestros', 'Gestión de Siniestros'),
    ('servicio_militar', 'Servicio Militar', 'Servicio Militar'),
    ('gestion_riesgos', 'Gestión de Riesgos', 'Gestión de Riesgos'),
    ('sin_servicio', 'Sin servicio registrado', null)
