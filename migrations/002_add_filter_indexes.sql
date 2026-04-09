-- Filter indexes for common retrieval predicates in avinash.bank_offers.
-- loan_type supports fast narrowing for product-specific searches.
CREATE INDEX IF NOT EXISTS idx_bank_offers_loan_type
    ON avinash.bank_offers (loan_type);

-- bank_name supports bank mention filters and direct lender lookups.
CREATE INDEX IF NOT EXISTS idx_bank_offers_bank_name
    ON avinash.bank_offers (bank_name);

-- min_cibil_score supports eligibility filtering for user credit-score queries.
CREATE INDEX IF NOT EXISTS idx_bank_offers_min_cibil_score
    ON avinash.bank_offers (min_cibil_score);

-- interest_rate_min supports low-interest sorting and range-style offer scans.
CREATE INDEX IF NOT EXISTS idx_bank_offers_interest_rate_min
    ON avinash.bank_offers (interest_rate_min);
