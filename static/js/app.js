document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('promptForm');
    const promptInput = document.getElementById('prompt');
    const submitBtn = document.getElementById('submitBtn');
    const spinner = submitBtn.querySelector('.spinner-border');
    const resultsDiv = document.getElementById('results');
    const errorDiv = document.getElementById('error');
    const modelResponsesDiv = document.getElementById('modelResponses');
    const confidenceBar = document.getElementById('confidenceBar');
    const confidenceText = document.getElementById('confidenceText');
    const synthesisText = document.getElementById('synthesisText');
    const analysisText = document.getElementById('analysisText');
    const dissentSection = document.getElementById('dissentSection');
    const dissentText = document.getElementById('dissentText');
    const copyBtn = document.getElementById('copyBtn');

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

    const setLoading = (isLoading) => {
        submitBtn.disabled = isLoading;
        submitBtn.setAttribute('aria-busy', String(isLoading));
        form.setAttribute('aria-busy', String(isLoading));
        spinner.classList.toggle('d-none', !isLoading);
    };

    const showError = (message) => {
        errorDiv.textContent = message;
        errorDiv.classList.remove('d-none');
        errorDiv.focus({preventScroll: true});
    };

    form.addEventListener('submit', async (event) => {
        event.preventDefault();

        resultsDiv.classList.add('d-none');
        errorDiv.classList.add('d-none');
        setLoading(true);

        try {
            const response = await fetch('/process', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    prompt: promptInput.value,
                }),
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

            displayResults(data.result || {});
            resultsDiv.classList.remove('d-none');
            resultsDiv.setAttribute('tabindex', '-1');
            resultsDiv.focus({preventScroll: true});
        } catch (error) {
            const message = error instanceof Error ? error.message : 'An unexpected error occurred.';
            showError(message);
        } finally {
            setLoading(false);
        }
    });

    copyBtn.addEventListener('click', async () => {
        const originalLabel = 'Copy';

        try {
            await navigator.clipboard.writeText(synthesisText.textContent || '');
            copyBtn.textContent = 'Copied';
            copyBtn.setAttribute('aria-label', 'Synthesized response copied');
            window.setTimeout(() => {
                copyBtn.textContent = originalLabel;
                copyBtn.setAttribute('aria-label', 'Copy synthesized response');
            }, 2000);
        } catch {
            copyBtn.textContent = 'Failed';
            copyBtn.setAttribute('aria-label', 'Could not copy synthesized response');
            window.setTimeout(() => {
                copyBtn.textContent = originalLabel;
                copyBtn.setAttribute('aria-label', 'Copy synthesized response');
            }, 2000);
        }
    });

    function createModelResponse(response, index) {
        const confidence = clampConfidence(response.confidence);
        const responseText = String(response.response || response.error || 'No response');
        const modelName = String(response.model || 'Unknown model');
        const thoughtProcessMatch = /<thought_process>([\s\S]*?)<\/thought_process>/i.exec(responseText);
        const answerMatch = /<answer>([\s\S]*?)<\/answer>/i.exec(responseText);
        const thoughtProcess = thoughtProcessMatch ? thoughtProcessMatch[1].trim() : 'No thought process provided.';
        const answer = answerMatch ? answerMatch[1].trim() : responseText;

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
        const badge = createElement('span', 'model-confidence', `Confidence ${(confidence * 100).toFixed(1)}%`);
        trigger.append(name, badge);
        button.append(trigger);
        header.append(button);

        const collapse = createElement('div', `accordion-collapse collapse${index === 0 ? ' show' : ''}`);
        collapse.id = `model-${index}`;
        collapse.setAttribute('aria-labelledby', header.id);
        collapse.setAttribute('data-bs-parent', '#modelResponses');

        const body = createElement('div', 'accordion-body');
        const responseGrid = createElement('div', 'model-response-grid');

        const thoughtBlock = createElement('section', 'model-response-block');
        const thoughtHeading = createElement('h4', '', 'Thought process');
        const thoughtCopy = createElement('div', 'response-copy', thoughtProcess);
        thoughtBlock.append(thoughtHeading, thoughtCopy);

        const answerBlock = createElement('section', 'model-response-block');
        const answerHeading = createElement('h4', '', 'Answer');
        const answerCopy = createElement('div', 'response-copy', answer);
        answerBlock.append(answerHeading, answerCopy);

        responseGrid.append(thoughtBlock, answerBlock);
        body.append(responseGrid);
        collapse.append(body);
        item.append(header, collapse);

        return item;
    }

    function displayResults(result) {
        modelResponsesDiv.replaceChildren();

        const responses = Array.isArray(result.model_responses) ? result.model_responses : [];
        responses.forEach((response, index) => {
            modelResponsesDiv.append(createModelResponse(response || {}, index));
        });

        if (responses.length === 0) {
            const emptyState = createElement('div', 'neo-alert', 'No individual model responses were returned.');
            modelResponsesDiv.append(emptyState);
        }

        const synthesis = result.synthesis && typeof result.synthesis === 'object' ? result.synthesis : {};
        const finalConfidence = clampConfidence(synthesis.confidence);
        const confidencePercentage = finalConfidence * 100;

        confidenceBar.style.width = `${confidencePercentage}%`;
        confidenceBar.setAttribute('aria-valuenow', String(Math.round(confidencePercentage)));
        confidenceText.textContent = `${confidencePercentage.toFixed(1)}%`;

        synthesisText.textContent = synthesis.synthesis || 'No synthesis was returned.';
        analysisText.textContent = synthesis.analysis || 'No analysis was returned.';

        const dissent = String(synthesis.dissent || '').trim();
        dissentText.textContent = dissent;
        dissentSection.classList.toggle('d-none', !dissent);
    }
});
