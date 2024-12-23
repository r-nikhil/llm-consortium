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

    function displayResults(result) {
        // Clear previous responses
        modelResponsesDiv.innerHTML = '';
        
        // Display individual model responses
        result.model_responses.forEach(response => {
            const confidence = response.confidence || 0;
            const responseHtml = `
                <div class="col-md-6 mb-4">
                    <div class="card h-100">
                        <div class="card-header">
                            <h5 class="card-title mb-0">${response.model}</h5>
                        </div>
                        <div class="card-body">
                            <div class="mb-3">
                                <div class="progress">
                                    <div class="progress-bar" role="progressbar" 
                                         style="width: ${confidence * 100}%" 
                                         aria-valuenow="${confidence * 100}" 
                                         aria-valuemin="0" 
                                         aria-valuemax="100">
                                    </div>
                                </div>
                                <small class="text-muted">Confidence: ${(confidence * 100).toFixed(1)}%</small>
                            </div>
                            <p class="card-text">${response.response || response.error || 'No response'}</p>
                        </div>
                    </div>
                </div>
            `;
            modelResponsesDiv.insertAdjacentHTML('beforeend', responseHtml);
        });

        // Display synthesis results
        const synthesis = result.synthesis;
        const confidencePercentage = (synthesis.confidence * 100).toFixed(1);
        
        confidenceBar.style.width = `${confidencePercentage}%`;
        confidenceText.textContent = `${confidencePercentage}%`;
        synthesisText.textContent = synthesis.synthesis;
        analysisText.textContent = synthesis.analysis;
        
        if (synthesis.dissent) {
            dissentText.textContent = synthesis.dissent;
            dissentSection.classList.remove('d-none');
        } else {
            dissentSection.classList.add('d-none');
        }
    }
});
