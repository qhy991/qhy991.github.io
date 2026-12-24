(() => {
    const menuToggle = document.querySelector('[data-menu-toggle]');
    const menu = document.querySelector('[data-menu]');
    const header = document.querySelector('[data-header]');
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const menuHome = menu?.parentElement;
    const mobileMenu = window.matchMedia('(max-width: 760px)');

    const setMenuOpen = (open) => {
        if (!menuToggle || !menu) return;
        menuToggle.setAttribute('aria-expanded', String(open));
        menu.classList.toggle('is-open', open);
        document.body.classList.toggle('menu-open', open);
        header?.classList.toggle('is-menu-open', open);
        // Lift the panel out of the header so a filtered or transformed ancestor
        // cannot shrink the overlay to a side strip.
        if (mobileMenu.matches) {
            if (open) document.body.appendChild(menu);
            else if (menuHome) menuHome.appendChild(menu);
        }
        if (open) {
            const firstLink = menu.querySelector('a');
            firstLink?.focus();
        }
    };

    if (menuToggle && menu) {
        menuToggle.addEventListener('click', () => {
            const isOpen = menuToggle.getAttribute('aria-expanded') === 'true';
            setMenuOpen(!isOpen);
        });

        menu.querySelectorAll('a').forEach((link) => {
            link.addEventListener('click', () => setMenuOpen(false));
        });

        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && menuToggle.getAttribute('aria-expanded') === 'true') {
                setMenuOpen(false);
                menuToggle.focus();
            }
        });
    }

    const updateHeader = () => header?.classList.toggle('is-scrolled', window.scrollY > 24);
    updateHeader();
    window.addEventListener('scroll', updateHeader, { passive: true });

    document.querySelectorAll('[data-year]').forEach((node) => {
        node.textContent = String(new Date().getFullYear());
    });

    const revealNodes = document.querySelectorAll('[data-reveal]');
    if (reducedMotion || !('IntersectionObserver' in window)) {
        revealNodes.forEach((node) => node.classList.add('is-visible'));
        return;
    }

    const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            entry.target.classList.add('is-visible');
            observer.unobserve(entry.target);
        });
    }, { threshold: 0.12, rootMargin: '0px 0px -48px' });

    revealNodes.forEach((node) => observer.observe(node));
})();
