document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('promptForm');
    const promptInput = document.getElementById('prompt');
    const submitBtn = document.getElementById('submitBtn');
    const submitLabel = submitBtn.querySelector('.submit-label');
    const spinner = submitBtn.querySelector('.spinner-border');
    const requestStatus = document.getElementById('requestStatus');
    const resultsDiv = document.getElementById('results');
    const errorDiv = document.getElementById('error');
    const errorText = document.getElementById('errorText');
    const retryBtn = document.getElementById('retryBtn');
    const modelResponsesDiv = document.getElementById('modelResponses');
    const confidenceBar = document.getElementById('confidenceBar');
    const confidenceText = document.getElementById('confidenceText');
    const synthesisText = document.getElementById('synthesisText');
    const analysisText = document.getElementById('analysisText');
    const synthesisDetails = document.getElementById('synthesisDetails');
    const dissentSection = document.getElementById('dissentSection');
    const dissentText = document.getElementById('dissentText');
    const copyBtn = document.getElementById('copyBtn');
    const copyStatus = document.getElementById('copyStatus');
    const runStatus = document.getElementById('runStatus');
    const iterationCount = document.getElementById('iterationCount');
    const apiCallCount = document.getElementById('apiCallCount');
    const totalTokens = document.getElementById('totalTokens');
    const elapsedTime = document.getElementById('elapsedTime');
    const modelCount = Number(form.dataset.modelCount || 3);

    let requestController = null;

    const clampConfidence = (value) => {
        const confidence = Number(value);
        if (!Number.isFinite(confidence)) {
            return 0;
        }
        return Math.min(1, Math.max(0, confidence));
    };

    const createElement = (tagName, className, text) => {
        const element = document.createElement(tagName);
        if (className) {
            element.className = className;
        }
        if (text !== undefined) {
            element.textContent = text;
        }
        return element;
    };

    const normalizedList = (value) => {
        if (!Array.isArray(value)) {
            return [];
        }
        return value.map((item) => String(item).trim()).filter(Boolean);
    };

    const renderList = (container, items, emptyText = 'None reported.') => {
        container.replaceChildren();
        const normalizedItems = normalizedList(items);
        if (normalizedItems.length === 0) {
            container.textContent = emptyText;
            return;
        }

        const list = createElement('ul', 'response-list');
        normalizedItems.forEach((item) => list.append(createElement('li', '', item)));
        container.append(list);
    };

    const setLoading = (isLoading) => {
        submitBtn.disabled = isLoading;
        submitBtn.setAttribute('aria-busy', String(isLoading));
        form.setAttribute('aria-busy', String(isLoading));
        spinner.classList.toggle('d-none', !isLoading);
        submitLabel.textContent = isLoading ? 'Running consortium…' : 'Send to the consortium';
        requestStatus.textContent = isLoading
            ? `Querying ${modelCount} contributors in parallel, then running the judge…`
            : requestStatus.textContent;
    };

    const resetMessages = () => {
        resultsDiv.classList.add('d-none');
        errorDiv.classList.add('d-none');
        errorText.textContent = '';
        copyStatus.textContent = '';
        copyBtn.textContent = 'Copy';
        requestStatus.textContent = '';
    };

    const showError = (message) => {
        resultsDiv.classList.add('d-none');
        errorText.textContent = message;
        errorDiv.classList.remove('d-none');
        requestStatus.textContent = 'The request did not complete.';
        errorDiv.focus();
    };

    promptInput.addEventListener('input', () => {
        promptInput.setCustomValidity('');
    });

    retryBtn.addEventListener('click', () => {
        form.requestSubmit();
    });

    form.addEventListener('submit', async (event) => {
        event.preventDefault();

        const prompt = promptInput.value.trim();
        if (!prompt) {
            promptInput.setCustomValidity('Enter a prompt to continue.');
            promptInput.reportValidity();
            return;
        }

        resetMessages();
        setLoading(true);
        requestController = new AbortController();
        const timeoutId = window.setTimeout(() => requestController.abort(), 120000);

        try {
            const response = await fetch('/process', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({prompt}),
                signal: requestController.signal,
            });

            const responseText = await response.text();
            let data;

            try {
                data = JSON.parse(responseText);
            } catch {
                throw new Error(`The server returned an unreadable response (${response.status}).`);
            }

            if (!response.ok || !data.success) {
                throw new Error(data.error || `The request failed (${response.status}).`);
            }

            if (
                !data.result
                || typeof data.result !== 'object'
                || !Array.isArray(data.result.model_responses)
                || !data.result.synthesis
                || typeof data.result.synthesis !== 'object'
            ) {
                throw new Error('The server returned an incomplete consortium result.');
            }

            displayResults(data.result);
            resultsDiv.classList.remove('d-none');
            resultsDiv.focus();
        } catch (error) {
            const message = error instanceof DOMException && error.name === 'AbortError'
                ? 'The consortium took longer than two minutes. Try a shorter prompt.'
                : error instanceof Error
                    ? error.message
                    : 'An unexpected error occurred.';
            showError(message);
        } finally {
            window.clearTimeout(timeoutId);
            requestController = null;
            setLoading(false);
        }
    });

    copyBtn.addEventListener('click', async () => {
        const text = synthesisText.textContent || '';

        try {
            await navigator.clipboard.writeText(text);
            copyBtn.textContent = 'Copied';
            copyStatus.textContent = 'Synthesized response copied to the clipboard.';
        } catch {
            copyBtn.textContent = 'Failed';
            copyStatus.textContent = 'Could not copy the synthesized response.';
        }

        copyBtn.focus();

        window.setTimeout(() => {
            copyBtn.textContent = 'Copy';
        }, 2000);
    });

    function createModelSection(title, value, {wide = false, emptyText} = {}) {
        const blockClass = wide
            ? 'model-response-block model-response-block--wide'
            : 'model-response-block';
        const block = createElement('section', blockClass);
        block.append(createElement('h4', '', title));
        const copy = createElement('div', 'response-copy');
        if (Array.isArray(value)) {
            renderList(copy, value, emptyText);
        } else {
            copy.textContent = String(value || emptyText || 'None reported.');
        }
        block.append(copy);
        return block;
    }

    function createModelResponse(response, index) {
        const completed = response.status === 'completed';
        const confidence = clampConfidence(response.confidence);
        const modelName = String(response.model || response.requested_model || 'Unknown model');

        const item = createElement('div', 'accordion-item');
        const header = createElement('h3', 'accordion-header');
        header.id = `model-heading-${index}`;

        const button = createElement('button', `accordion-button${index === 0 ? '' : ' collapsed'}`);
        button.type = 'button';
        button.setAttribute('data-bs-toggle', 'collapse');
        button.setAttribute('data-bs-target', `#model-${index}`);
        button.setAttribute('aria-expanded', String(index === 0));
        button.setAttribute('aria-controls', `model-${index}`);

        const trigger = createElement('span', 'model-trigger');
        const name = createElement('span', 'model-name', modelName);
        const badgeText = completed
            ? `Confidence ${(confidence * 100).toFixed(1)}%`
            : String(response.status || 'failed').replaceAll('_', ' ');
        const badgeClass = completed
            ? 'model-confidence'
            : 'model-confidence model-confidence--error';
        const badge = createElement('span', badgeClass, badgeText);
        trigger.append(name, badge);
        button.append(trigger);
        header.append(button);

        const collapse = createElement('div', `accordion-collapse collapse${index === 0 ? ' show' : ''}`);
        collapse.id = `model-${index}`;
        collapse.setAttribute('aria-labelledby', header.id);
        collapse.setAttribute('data-bs-parent', '#modelResponses');
        collapse.setAttribute('role', 'region');

        const body = createElement('div', 'accordion-body');
        const usage = response.usage && typeof response.usage === 'object' ? response.usage : {};
        const meta = createElement('div', 'model-meta');
        meta.append(
            createElement('span', '', `${Number(response.latency_ms || 0).toLocaleString()} ms`),
            createElement('span', '', `${Number(usage.total_tokens || 0).toLocaleString()} tokens`),
        );
        body.append(meta);

        const responseGrid = createElement('div', 'model-response-grid');
        if (completed) {
            responseGrid.append(
                createModelSection('Answer', response.response, {wide: true}),
                createModelSection('Key points', response.key_points),
                createModelSection('Assumptions', response.assumptions),
                createModelSection('Uncertainties', response.uncertainties),
            );
        } else {
            responseGrid.append(
                createModelSection(
                    'Contributor status',
                    response.error || 'This contributor did not return a usable response.',
                    {wide: true},
                ),
            );
        }

        body.append(responseGrid);
        collapse.append(body);
        item.append(header, collapse);
        return item;
    }

    function setRunStatus(metadata) {
        const failedModels = normalizedList(metadata.failed_models);
        if (failedModels.length > 0) {
            runStatus.textContent = 'Partial consensus';
            return;
        }

        const labels = {
            confidence_threshold_met: 'Threshold met',
            judge_complete: 'Judge complete',
            max_iterations_reached: 'Best after max rounds',
        };
        runStatus.textContent = labels[metadata.stop_reason] || 'Consensus output';
    }

    function displayResults(result) {
        modelResponsesDiv.replaceChildren();
        result.model_responses.forEach((response, index) => {
            modelResponsesDiv.append(createModelResponse(response || {}, index));
        });

        if (result.model_responses.length === 0) {
            modelResponsesDiv.append(
                createElement('div', 'neo-alert', 'No contributor responses were returned.'),
            );
        }

        const synthesis = result.synthesis;
        const finalConfidence = clampConfidence(synthesis.confidence);
        const confidencePercentage = finalConfidence * 100;
        confidenceBar.value = confidencePercentage;
        confidenceBar.textContent = `${confidencePercentage.toFixed(1)}%`;
        confidenceText.textContent = `${confidencePercentage.toFixed(1)}%`;
        synthesisText.textContent = String(synthesis.synthesis || 'No synthesis was returned.');
        renderList(analysisText, synthesis.analysis, 'No analysis was returned.');

        const dissent = normalizedList(synthesis.dissent);
        renderList(dissentText, dissent);
        dissentSection.classList.toggle('d-none', dissent.length === 0);
        synthesisDetails.classList.toggle('response-grid--single', dissent.length === 0);

        const metadata = result.metadata && typeof result.metadata === 'object'
            ? result.metadata
            : {};
        const usage = metadata.usage && typeof metadata.usage === 'object'
            ? metadata.usage
            : {};
        iterationCount.textContent = Number(metadata.iteration_count || 0).toLocaleString();
        apiCallCount.textContent = `${Number(metadata.api_calls_succeeded || 0).toLocaleString()} / ${Number(metadata.api_calls_attempted || 0).toLocaleString()}`;
        totalTokens.textContent = Number(usage.total_tokens || 0).toLocaleString();
        elapsedTime.textContent = `${(Number(metadata.elapsed_ms || 0) / 1000).toFixed(1)} s`;
        setRunStatus(metadata);

        requestStatus.textContent = `Complete: ${result.model_responses.length} contributors and ${metadata.iteration_count || 0} iteration(s).`;
    }
});
