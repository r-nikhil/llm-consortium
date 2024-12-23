document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('promptForm');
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

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        // Reset UI state
        resultsDiv.classList.add('d-none');
        errorDiv.classList.add('d-none');
        submitBtn.disabled = true;
        spinner.classList.remove('d-none');
        
        try {
            const response = await fetch('/process', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    prompt: document.getElementById('prompt').value
                })
            });
            
            const data = await response.json();
            
            if (!data.success) {
                throw new Error(data.error || 'An error occurred while processing your request');
            }
            
            // Display results
            displayResults(data.result);
            resultsDiv.classList.remove('d-none');
            
        } catch (error) {
            errorDiv.textContent = error.message;
            errorDiv.classList.remove('d-none');
        } finally {
            submitBtn.disabled = false;
            spinner.classList.add('d-none');
        }
    });

    window.copySynthesis = async function() {
        const text = document.getElementById('synthesisText').textContent;
        try {
            await navigator.clipboard.writeText(text);
            const btn = document.querySelector('.copy-btn');
            btn.innerHTML = '<i class="fas fa-check"></i>';
            setTimeout(() => {
                btn.innerHTML = '<i class="fas fa-copy"></i>';
            }, 2000);
        } catch (err) {
            console.error('Failed to copy text:', err);
        }
    };

    function displayResults(result) {
        // Clear previous responses
        modelResponsesDiv.innerHTML = '';
        
        // Display individual model responses as accordion items
        result.model_responses.forEach((response, index) => {
            const confidence = response.confidence || 0;
            const responseText = response.response || response.error || 'No response';
            
            // Extract thought process and answer using regex
            const thoughtProcessMatch = /<thought_process>([\s\S]*?)<\/thought_process>/i.exec(responseText);
            const answerMatch = /<answer>([\s\S]*?)<\/answer>/i.exec(responseText);
            
            const thoughtProcess = thoughtProcessMatch ? thoughtProcessMatch[1].trim() : 'No thought process provided';
            const answer = answerMatch ? answerMatch[1].trim() : responseText;
            
            const responseHtml = `
                <div class="accordion-item">
                    <h2 class="accordion-header">
                        <button class="accordion-button ${index === 0 ? '' : 'collapsed'}" type="button" 
                                data-bs-toggle="collapse" data-bs-target="#model-${index}"
                                aria-expanded="${index === 0 ? 'true' : 'false'}" aria-controls="model-${index}">
                            <div class="d-flex align-items-center w-100">
                                <strong class="me-auto">${response.model}</strong>
                                <span class="badge bg-primary ms-2">Confidence: ${(confidence * 100).toFixed(1)}%</span>
                            </div>
                        </button>
                    </h2>
                    <div id="model-${index}" class="accordion-collapse collapse ${index === 0 ? 'show' : ''}"
                         data-bs-parent="#modelResponses">
                        <div class="accordion-body">
                            <div class="mb-4">
                                <h5 class="text-primary">Thought Process</h5>
                                <div class="border-start border-primary ps-3">
                                    <p class="mb-0">${thoughtProcess}</p>
                                </div>
                            </div>
                            <div>
                                <h5 class="text-success">Final Response</h5>
                                <div class="border-start border-success ps-3">
                                    <p class="mb-0">${answer}</p>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            `;
            modelResponsesDiv.insertAdjacentHTML('beforeend', responseHtml);
        });

        // Function to escape HTML and preserve formatting
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        // Display synthesis results
        const synthesis = result.synthesis;
        const confidencePercentage = (synthesis.confidence * 100).toFixed(1);
        
        confidenceBar.style.width = `${confidencePercentage}%`;
        confidenceText.textContent = `${confidencePercentage}%`;
        synthesisText.innerHTML = escapeHtml(synthesis.synthesis);
        analysisText.innerHTML = escapeHtml(synthesis.analysis);
        
        if (synthesis.dissent) {
            dissentText.innerHTML = escapeHtml(synthesis.dissent);
            dissentSection.classList.remove('d-none');
        } else {
            dissentSection.classList.add('d-none');
        }
    }
});
