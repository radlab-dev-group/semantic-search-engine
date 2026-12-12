# Jak działa wyszukiwarka semantyczna za pośrednictwem MCP?

Wyszukiwarka udostępnia swoje funkcje agentom AI za pośrednictwem protokołu MCP (Model Context Protocol). Dzięki temu agent może samodzielnie korzystać z wyszukiwania dokumentów, pobierać ich treść i wykorzystywać odnalezione informacje do przygotowywania odpowiedzi na pytania użytkownika.

Cały proces przebiega następująco:

**1. Udostępnienie funkcji wyszukiwarki**

Po nawiązaniu połączenia agent AI otrzymuje listę dostępnych funkcji wyszukiwarki wraz z opisem ich działania i wymaganymi parametrami.

Dzięki temu wie, jakie operacje może wykonać, np.:
- sprawdzić dostępne zbiory dokumentów;
- wyszukać informacje w wybranym zbiorze;
- pobrać pełną treść dokumentu;
- wygenerować odpowiedź na podstawie wyników wyszukiwania;
- sprawdzić historię wcześniejszych zapytań.

**2. Pytanie użytkownika**

Użytkownik zadaje agentowi pytanie w naturalnym języku, np.:

„Co mówią regulaminy o retencji danych?”

Agent analizuje pytanie i decyduje, że do przygotowania odpowiedzi potrzebuje informacji z dokumentów. W związku z tym wybiera odpowiednie funkcje wyszukiwarki.

**3. Wybór zbioru dokumentów**

Agent może najpierw sprawdzić, jakie zbiory dokumentów są dostępne. Otrzymuje ich nazwy, opisy, liczbę dokumentów oraz domyślne ustawienia wyszukiwania.

Na tej podstawie wybiera odpowiedni zbiór, np. „regulaminy”.

**4. Uruchomienie wyszukiwania**

Agent przekazuje do wyszukiwarki pytanie oraz wybrany zbiór dokumentów.

Od tego momentu wyszukiwarka samodzielnie realizuje cały proces wyszukiwania:
- analizuje język i znaczenie zapytania;
- wyszukuje fragmenty dokumentów na podstawie podobieństwa znaczeniowego;
- dodatkowo sprawdza dopasowanie konkretnych słów i fraz;
- łączy wyniki z różnych metod wyszukiwania;
- ocenia ich trafność i porządkuje według dopasowania;
- uwzględnia ustawienia i filtry przypisane do danego zbioru.

**5. Przekazanie wyników agentowi**

Po zakończeniu wyszukiwania agent otrzymuje listę najlepiej dopasowanych fragmentów dokumentów.

Każdy wynik zawiera podstawowe informacje, takie jak nazwa dokumentu, numer strony, treść fragmentu oraz ocena jego dopasowania do zapytania.

Wyniki są przekazywane w zoptymalizowanej formie, tak aby agent otrzymał najważniejsze informacje bez konieczności przetwarzania dużych ilości zbędnych danych technicznych.

Każde wyszukiwanie otrzymuje również własny identyfikator, który pozwala później odwołać się do konkretnego zapytania i jego wyników.

**6. Pobranie pełnej treści dokumentu (opcjonalnie)**

Jeśli agent uzna, że odnalezione fragmenty nie dostarczają wystarczającego kontekstu, może skorzystać z kolejnej funkcji MCP i pobrać pełną treść wybranego dokumentu.

Dzięki temu może przeanalizować szerszy kontekst, a nie tylko pojedynczy fragment.

Długi dokument jest przekazywany w ograniczonych oknach tekstu. Jeżeli odpowiedź zawiera `next_cursor`, agent wywołuje funkcję ponownie, przekazując **wyłącznie** ten kursor jako parametr `cursor`. Kursor pamięta zbiór, identyfikator dokumentu, typ chunków, stronę i dokładny offset znaku. Dzięki temu kolejne okna nie pomijają tekstu i nie wracają w nieskończoność do strony pierwotnego trafienia. Przy małym `SSE_MCP_TOTAL_CHAR_BUDGET` okno jest zawężane przed utworzeniem kursora; dla odczytu dokumentów zalecany jest budżet co najmniej `1000` znaków.

**7. Wygenerowanie odpowiedzi (opcjonalnie)**

Agent może przekazać zapisany `query_response_id` do funkcji `generate_answer`. Wyszukiwarka przygotowuje wtedy odpowiedź opartą na znalezionych fragmentach i zaopatruje ją w numerowane odwołania do źródeł. Odpowiedź jest zapisywana obok danego wyszukiwania w historii konta.

Gdy pytanie jest kontynuacją rozmowy (np. „a jaka jest jego pensja?”), funkcja `rewrite_query` może najpierw przeformułować je w samodzielne zapytanie. Agent przekazuje do niej ograniczoną listę wcześniejszych tur w postaci `{user, assistant}`.

**8. Ponowne odczytanie wyników**

Funkcje `list_search_history` i `get_search` pozwalają wrócić do wcześniejszego wyszukiwania bez ponownego przeliczania zapytania. Lista historii obsługuje `offset` i `limit`, a duży wynik można czytać stronami przez `hit_offset` oraz `hit_limit`.

**9. Bezpieczeństwo i zakres danych**

Serwer może ograniczać dostęp do wskazanych zbiorów przez `SSE_MCP_ALLOW_COLLECTIONS`. Ograniczenie obowiązuje także przy odczycie historii, generowaniu odpowiedzi, metadanych i informacji o koncie. Żądanie obejmujące jednocześnie zbiór dozwolony i niedozwolony jest odrzucane.

W trybie HTTP uwierzytelnienie klienta MCP jest odrębne od poświadczeń serwera do API. Serwer obsługuje statyczny token Bearer dla jednej zaufanej grupy albo tryb `SSE_MCP_PASSTHROUGH_AUTH=true`, w którym token Bearer każdego klienta jest jego własnym tokenem SSE. Drugi wariant zachowuje uprawnienia i historię osobno dla każdego użytkownika. Przy nasłuchu na adresie innym niż loopback uwierzytelniony serwer wymaga publicznego adresu `SSE_MCP_PUBLIC_URL` z `https://`. Na wspólnym koncie serwisowym narzędzia historii i generowania odpowiedzi są domyślnie ukryte, chyba że administrator jawnie zezwoli na wspólną historię.

Wyszukiwanie i generowanie odpowiedzi nie zmieniają indeksu dokumentów, ale zapisują wpisy w historii — dlatego ich adnotacje MCP informują o tym efekcie. Pozostałe narzędzia odczytu nie modyfikują danych.