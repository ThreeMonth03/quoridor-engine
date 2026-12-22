export function createView(document) {
    const $ = (id) => document.getElementById(id);

    function html(tag, text, className) {
        const element = document.createElement(tag);
        if (text !== undefined) element.textContent = text;
        if (className) element.className = className;
        return element;
    }

    function svg(parent, tag, attributes, label) {
        const element = document.createElementNS(
            "http://www.w3.org/2000/svg",
            tag,
        );
        for (const [key, value] of Object.entries(attributes)) {
            element.setAttribute(key, value);
        }
        if (label !== undefined) element.textContent = label;
        parent.append(element);
        return element;
    }

    function showText(id, text) {
        const element = $(id);
        if (element.textContent !== text) element.textContent = text;
    }

    function showError(id, message) {
        showText(id, message || "");
        $(id).hidden = !message;
    }

    return { $, html, svg, showText, showError };
}
