(() => {
    const buttons = [...document.querySelectorAll('[data-filter]')];
    const cards = [...document.querySelectorAll('[data-project-card]')];
    const search = document.querySelector('[data-project-search]');
    const results = document.querySelector('[data-results]');
    const empty = document.querySelector('[data-empty-projects]');
    const reset = document.querySelector('[data-reset-projects]');
    let activeFilter = 'all';

    if (cards.length) {
        const update = () => {
            const query = search?.value.trim().toLowerCase() || '';
            let visible = 0;

            cards.forEach((card) => {
                const tags = card.dataset.tags?.split(' ') || [];
                const matchesFilter = activeFilter === 'all' || tags.includes(activeFilter);
                const matchesQuery = !query || card.textContent.toLowerCase().includes(query);
                card.hidden = !(matchesFilter && matchesQuery);
                if (!card.hidden) visible += 1;
            });

            if (results) results.textContent = `${visible} project${visible === 1 ? '' : 's'} shown`;
            if (empty) empty.hidden = visible !== 0;
        };

        buttons.forEach((button) => {
            button.addEventListener('click', () => {
                activeFilter = button.dataset.filter || 'all';
                buttons.forEach((item) => {
                    const active = item === button;
                    item.classList.toggle('is-active', active);
                    item.setAttribute('aria-pressed', String(active));
                });
                update();
            });
        });

        search?.addEventListener('input', update);
        reset?.addEventListener('click', () => {
            activeFilter = 'all';
            if (search) search.value = '';
            buttons.forEach((item) => {
                const active = item.dataset.filter === 'all';
                item.classList.toggle('is-active', active);
                item.setAttribute('aria-pressed', String(active));
            });
            update();
            search?.focus();
        });
        update();
    }

    const noteSearch = document.querySelector('[data-note-search]');
    const noteCards = [...document.querySelectorAll('[data-note-card]')];
    const noteResults = document.querySelector('[data-note-results]');
    const noteEmpty = document.querySelector('[data-empty-notes]');
    const noteReset = document.querySelector('[data-reset-notes]');

    if (noteSearch && noteCards.length) {
        const updateNotes = () => {
            const query = noteSearch.value.trim().toLowerCase();
            let visible = 0;
            noteCards.forEach((card) => {
                const match = !query || card.textContent.toLowerCase().includes(query);
                card.hidden = !match;
                if (match) visible += 1;
            });
            if (noteResults) noteResults.textContent = `${visible} note${visible === 1 ? '' : 's'} shown`;
            if (noteEmpty) noteEmpty.hidden = visible !== 0;
            document.querySelectorAll('.page-title-row, .notes-divider, .post-grid').forEach((node) => {
                node.hidden = Boolean(query) && visible === 0;
            });
        };

        noteSearch.addEventListener('input', updateNotes);
        noteReset?.addEventListener('click', () => {
            noteSearch.value = '';
            updateNotes();
            noteSearch.focus();
        });
        updateNotes();
    }
})();
