/* Preview explicit Combined allocations and work; the server validates requests. */
(function (root, factory) {
    'use strict';
    const api = factory();
    if (typeof module === 'object' && module.exports) module.exports = api;
    if (root) root.DesignCombinedInputs = api;
})(typeof window === 'undefined' ? null : window, function () {
    'use strict';

    const sides = ['in_vitro', 'in_vivo'];
    const numeric = /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;
    const allocationLimits = Object.freeze({number_of_times: 30, replicates: 20});
    const defaults = Object.freeze({
        candidates: 100, recovery_candidate_simulations: 20000,
        ivivc_candidate_simulations: 20000, ivivc_propagation_draws: 10000000,
        ivivc_point_draws: 100000000,
    });

    function countOptions(value, {maximum = allocationLimits.replicates, maxChoices = maximum} = {}) {
        const tokens = String(value ?? '').trim().split(/[\s,]+/);
        if (tokens.length > maxChoices || tokens.some(token => !numeric.test(token))) return null;
        const values = tokens.map(Number);
        return values.every(value => Number.isInteger(value) && value >= 1 && value <= maximum) &&
            new Set(values).size === values.length ? values : null;
    }

    function expandSweep(spec, maxCandidates = defaults.candidates) {
        const selected = sides.filter(side => spec.sides?.includes(side));
        const invalid = (field, error, count = null) => ({
            valid: false, field, error, count, generatedSides: selected, variants: [],
        });
        if (!spec.enabled) return {valid: true, field: null, error: '', count: 0, generatedSides: [], variants: []};
        const mode = spec.mode === undefined ? 'matched' : spec.mode;
        if (!['matched', ...sides, 'independent'].includes(mode)) {
            return invalid('combined_sweep_mode', 'Choose how to combine the environment counts.');
        }
        if (!selected.length || (sides.includes(mode) && !selected.includes(mode))) {
            return invalid('combined_sweep_mode', 'The swept environment needs proposed measurements.');
        }
        const options = {};
        for (const side of selected) {
            const shared = mode === 'matched' || mode === side;
            const values = shared ? spec.shared : spec.environments?.[side];
            const prefix = shared ? 'combined_sweep_' : 'combined_sweep_' + side + '_';
            options[side] = {};
            for (const [key, maximum] of Object.entries(allocationLimits)) {
                const counts = countOptions(values?.[key] === undefined ? '3' : values[key], {maximum});
                if (!counts) return invalid(prefix + key,
                    'Use distinct whole counts from 1 to ' + maximum + ', separated by commas or spaces.');
                if (sides.includes(mode) && side !== mode && counts.length !== 1) {
                    return invalid(prefix + key, 'Use one count for the held environment, or choose independent sweeps.');
                }
                options[side][key] = counts;
            }
        }
        const countFor = side => options[side].number_of_times.length * options[side].replicates.length;
        const count = mode === 'matched' ? countFor(selected[0]) :
            selected.reduce((total, side) => total * countFor(side), 1);
        if (count > maxCandidates) return invalid('combined-candidates',
            'The sweep requests ' + count + ' candidates; use at most ' + maxCandidates + ' including named designs.', count);

        const allocations = side => options[side].number_of_times.flatMap(number_of_times =>
            options[side].replicates.map(replicates => ({number_of_times, replicates})));
        const combinations = mode === 'matched' ? allocations(selected[0]).map(pair =>
            Object.fromEntries(selected.map(side => [side, {...pair}]))) : selected.reduce((rows, side) =>
                rows.flatMap(row => allocations(side).map(pair => ({...row, [side]: pair}))), [{}]);
        const variants = combinations.map(allocation => ({
            variant_id: 's_' + mode + selected.map(side =>
                '_' + side.slice(3) + allocation[side].number_of_times + 'x' + allocation[side].replicates).join(''),
            name: 'Systematic [' + selected.map(side => side.replaceAll('_', ' ') +
                ' N=' + allocation[side].number_of_times + ', n=' + allocation[side].replicates).join('; ') + ']',
            allocation, replicate_counts: Object.fromEntries(selected.map(side => [side, allocation[side].replicates])),
            shared_coordinates: mode === 'matched' ? {...allocation[selected[0]]} : null,
            origin: 'systematic', sweep_mode: mode, sweep_id: 'systematic', is_sweep: count > 1,
            specification_index: -1, specification_name: 'Systematic sweep', combination_mode: mode,
        }));
        return {valid: true, field: null, error: '', count, generatedSides: selected, variants};
    }

    // Simulation and draw controls use integer text, unlike count lists which
    // also accept integral decimal or scientific notation.
    function integer(value, minimum, maximum) {
        if (typeof value === 'boolean' || value === null || value === undefined ||
                !/^[+-]?[0-9]+$/.test(String(value).trim())) return null;
        const number = Number(value);
        return Number.isSafeInteger(number) && number >= minimum && number <= maximum ? number : null;
    }

    function buildWorkload(input, suppliedLimits = {}) {
        const limits = {...defaults, ...suppliedLimits};
        limits.candidate_simulations = input.assessIVIVC ? limits.ivivc_candidate_simulations : limits.recovery_candidate_simulations;
        const issues = [];
        const issue = (field, code, message) => issues.push({field, code, message});
        const count = integer(input.candidateCount, 0, Number.MAX_SAFE_INTEGER);
        const simulations = integer(input.simulations === undefined ? 100 : input.simulations, 2, 200);
        const draws = input.assessIVIVC ? integer(input.intervalDraws === undefined ? 100 : input.intervalDraws, 2, 500) : 0;
        const unknownPoints = input.evaluationPoints === null || input.evaluationPoints === undefined;
        const points = !input.assessIVIVC ? 0 : unknownPoints ? null : integer(input.evaluationPoints, 0, Number.MAX_SAFE_INTEGER);
        if (count === null || count === 0) issue('combined-candidates', 'candidates', 'Include a valid sweep or a named candidate.');
        else if (count > limits.candidates) issue('combined-candidates', 'candidate_limit',
            'Use at most ' + limits.candidates + ' candidates including systematic and named designs.');
        if (simulations === null) issue('n_simulations', 'simulations', 'Use 2 to 200 whole simulated studies per candidate.');
        if (draws === null) issue('combined_interval_draws', 'draws', 'Use 2 to 500 whole IVIVC propagation draws.');
        if (input.assessIVIVC && !unknownPoints && points === null) issue('combined-assessments', 'evaluation_points',
            'Check the relationship and target evaluation inputs.');

        const candidateSimulations = count === null || simulations === null ? null : count * simulations;
        const propagationDraws = !input.assessIVIVC ? 0 : candidateSimulations === null || draws === null ? null : candidateSimulations * draws;
        const pointDraws = !input.assessIVIVC ? 0 : propagationDraws === null || points === null ? null : propagationDraws * points;
        if (candidateSimulations !== null && candidateSimulations > limits.candidate_simulations) {
            issue('n_simulations', 'simulation_limit',
                'The request exceeds ' + limits.candidate_simulations + ' candidate-study simulations. With ' +
                count + ' candidates, use at most ' + Math.floor(limits.candidate_simulations / count) + ' studies each, or fewer candidates.');
        }
        if (propagationDraws !== null && propagationDraws > limits.ivivc_propagation_draws) {
            issue('combined_interval_draws', 'propagation_limit',
                'Reduce candidates, simulated studies, or IVIVC draws to at most ' + limits.ivivc_propagation_draws + ' propagation draws.');
        }
        if (pointDraws !== null && pointDraws > limits.ivivc_point_draws) {
            issue('combined_interval_draws', 'point_limit',
                'Reduce evaluation points, candidates, simulated studies, or IVIVC draws to at most ' + limits.ivivc_point_draws + ' evaluated point draws.');
        }
        return {valid: issues.length === 0, issues, candidateCount: count, candidateSimulations,
            propagationDraws, pointDraws, evaluationPoints: points, limits};
    }

    return {allocationLimits, workloadLimits: defaults, countOptions, expandSweep, buildWorkload};
});
