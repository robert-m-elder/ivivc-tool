"""File roles and form mappings for the stateless study-design frontend.

Keep this metadata independent of the numerical/import modules so starting
the Flask app does not import the IVIVC application or numerical workflow.
"""


def _course(identifier, file_field, label, series_label=None):
    return {
        'id': identifier, 'file_field': file_field, 'label': label, 'kind': 'course',
        'series': [{'key': 'profile', 'label': series_label or label,
                    'time_default': 0, 'response_default': 1}],
    }


DATASETS = {
    'reference-file': _course('reference-file', 'reference_file', 'Prior in vivo reference data'),
    'ivivc-calibration-file': {
        'id': 'ivivc-calibration-file', 'file_field': 'ivivc_calibration_file',
        'label': 'Paired in vitro/in vivo calibration data', 'kind': 'pair',
        'series': [
            {'key': 'in_vitro', 'label': 'In vitro calibration', 'time_default': 0, 'response_default': 1},
            {'key': 'in_vivo', 'label': 'In vivo calibration', 'time_default': 2, 'response_default': 3},
        ],
    },
    'prediction-file': _course('prediction-file', 'prediction_file', 'Target in vitro prediction data'),
    'scaling-source-file': _course('scaling-source-file', 'scaling_source_file', 'Target in vitro time-course data'),
    'time-scale-file': {
        'id': 'time-scale-file', 'file_field': 'time_scale_file',
        'label': 'Empirical time-scale distribution', 'kind': 'ratios', 'series': [],
    },
    'existing-in-vitro-file': _course('existing-in-vitro-file', 'existing_in_vitro_file',
                                     'Existing in vitro calibration data'),
    'existing-in-vivo-file': _course('existing-in-vivo-file', 'existing_in_vivo_file',
                                    'Existing in vivo calibration data'),
    'cal-in-vitro-source-file': _course('cal-in-vitro-source-file', 'cal_in_vitro_source_file',
                                       'Expected in vitro calibration trajectory source'),
    'cal-in-vivo-source-file': _course('cal-in-vivo-source-file', 'cal_in_vivo_source_file',
                                      'Expected in vivo calibration trajectory source'),
    'cal-target-file': _course('cal-target-file', 'cal_target_file',
                               'Independent target in vitro prediction data'),
    'completed-target-file': _course('completed-target-file', 'completed_target_file',
                                    'Completed target-study observations'),
    'combined-existing-in-vitro-file': _course('combined-existing-in-vitro-file', 'combined_existing_in_vitro',
                                              'Retained in vitro observations'),
    'combined-existing-in-vivo-file': _course('combined-existing-in-vivo-file', 'combined_existing_in_vivo',
                                             'Retained in vivo observations'),
    'combined-in-vitro-source-file': _course('combined-in-vitro-source-file', 'combined_in_vitro_source_file',
                                            'Source of expected in vitro behavior'),
    'combined-in-vivo-source-file': _course('combined-in-vivo-source-file', 'combined_in_vivo_source_file',
                                           'Source of expected in vivo behavior'),
    'combined-reference-calibration-file': {
        'id': 'combined-reference-calibration-file', 'file_field': 'combined_reference_calibration_file',
        'label': 'Calibration data for the generating in vivo reference', 'kind': 'pair',
        'series': [
            {'key': 'in_vitro', 'label': 'In vitro reference calibration', 'time_default': 0, 'response_default': 1},
            {'key': 'in_vivo', 'label': 'In vivo reference calibration', 'time_default': 2, 'response_default': 3},
        ],
    },
    'combined-reference-target-file': _course('combined-reference-target-file', 'combined_reference_target_file',
                                              'Target in vitro data for the generating in vivo reference'),
    'combined-scaling-source-file': _course('combined-scaling-source-file', 'combined_scaling_source_file',
                                           'In vitro source for the scaled in vivo reference'),
    'combined-time-scale-file': {
        'id': 'combined-time-scale-file', 'file_field': 'combined_time_scale_file',
        'label': 'Empirical time-scale distribution for the generating in vivo reference',
        'kind': 'ratios', 'series': [],
    },
    'combined-target-file': _course('combined-target-file', 'combined_prediction',
                                    'Independent target in vitro prediction data'),
}
for _identifier, _field, _label in (
    ('future-sd-profile-file', 'future_sd_profile_file', 'Future in vivo individual-SD profile'),
    ('calibration-in-vitro-sd-profile-file', 'calibration_in_vitro_sd_profile_file',
     'Future calibration in vitro individual-SD profile'),
    ('calibration-in-vivo-sd-profile-file', 'calibration_in_vivo_sd_profile_file',
     'Future calibration in vivo individual-SD profile'),
    ('combined-in-vitro-sd-profile-file', 'combined_in_vitro_profile',
     'Future in vitro individual-SD profile'),
    ('combined-in-vivo-sd-profile-file', 'combined_in_vivo_profile',
     'Future in vivo individual-SD profile'),
):
    DATASETS[_identifier] = {
        'id': _identifier, 'file_field': _field, 'label': _label,
        'kind': 'sd_profile', 'series': [],
    }
del _identifier, _field, _label


COURSE_FIELDS = (
    'time_column', 'response_column', 'uncertainty', 'error_source',
    'error_value', 'error_column', 'count_source', 'count_value',
    'count_column', 'response_units',
)


def options_for(form, prefix, fields):
    """Keep absent options absent; an explicitly empty mapping is not a default."""
    return {field: form[prefix + field] for field in fields if prefix + field in form}
