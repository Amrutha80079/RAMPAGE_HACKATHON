document.addEventListener('DOMContentLoaded', () => {
    const spans = document.querySelectorAll('.floating-text span');
    spans.forEach((span, index) => {
        span.style.animationDelay = `${index * 0.5}s`;
    });
});