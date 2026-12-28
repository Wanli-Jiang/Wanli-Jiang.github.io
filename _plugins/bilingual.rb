# frozen_string_literal: true

require 'cgi'

module Bilingual
  # Generates paired /zh/ pages (home, pagination, archives, categories, tags)
  # and links English (_posts) and Chinese (_posts_zh) posts bidirectionally.
  class Generator < Jekyll::Generator
    safe true
    priority :low

    FILENAME_DATE_RE = /\A(\d{4}-\d{2}-\d{2})-(.+)\.\w+\z/.freeze

    def generate(site)
      zh_collection = site.collections['posts_zh']
      return unless zh_collection

      en_posts = site.posts.docs.reject { |p| p.data['hidden'] }
      en_by_basename = {}
      en_by_tid = {}
      en_posts.each do |post|
        en_by_basename[File.basename(post.path)] = post
        tid = post.data['translation_id']
        en_by_tid[tid] = post if tid && !tid.empty?
      end

      zh_docs = zh_collection.docs.reject { |p| p.data['hidden'] }

      zh_docs.each do |doc|
        normalize_zh_post(site, doc, en_by_basename, en_by_tid)
      end

      # Sort newest first, matching Jekyll's site.posts order (date desc, basename desc)
      zh_posts = zh_docs.sort do |a, b|
        cmp = b.date <=> a.date
        cmp.zero? ? File.basename(b.path) <=> File.basename(a.path) : cmp
      end

      # Wire same-language prev/next (previous = older, next = newer, matching Jekyll)
      zh_posts.each_with_index do |post, idx|
        post.data['lang_previous'] = idx + 1 < zh_posts.length ? zh_posts[idx + 1] : nil
        post.data['lang_next'] = idx.positive? ? zh_posts[idx - 1] : nil
      end

      # Build zh categories and tags maps (preserving newest-first post order)
      zh_categories = Hash.new { |h, k| h[k] = [] }
      zh_tags = Hash.new { |h, k| h[k] = [] }
      zh_posts.each do |post|
        Array(post.data['categories']).each { |c| zh_categories[c] << post }
        Array(post.data['tags']).each { |t| zh_tags[t] << post }
      end

      site.data['zh_posts'] = zh_posts
      site.data['zh_categories'] = zh_categories
      site.data['zh_tags'] = zh_tags

      # Build lookup sets of existing EN category/tag slugs for safe alt_url linking
      en_cat_slugs = {}
      site.categories.each_key { |c| en_cat_slugs[slug_for(c)] = "/categories/#{url_slug(c)}/" }
      en_tag_slugs = {}
      site.tags.each_key { |t| en_tag_slugs[slug_for(t)] = "/tags/#{url_slug(t)}/" }

      zh_cat_slugs = {}
      zh_categories.each_key { |c| zh_cat_slugs[slug_for(c)] = "/zh/categories/#{url_slug(c)}/" }
      zh_tag_slugs = {}
      zh_tags.each_key { |t| zh_tag_slugs[slug_for(t)] = "/zh/tags/#{url_slug(t)}/" }

      # Generate paginated /zh/ home pages
      generate_zh_home_pages(site, zh_posts)

      # Generate /zh/archives/, /zh/categories/, /zh/tags/
      generate_zh_tab_pages(site)

      # Generate /zh/categories/<slug>/ and /zh/tags/<slug>/
      generate_zh_taxonomy_pages(site, zh_categories, 'categories', 'category', en_cat_slugs, '/categories/')
      generate_zh_taxonomy_pages(site, zh_tags, 'tags', 'tag', en_tag_slugs, '/tags/')

      # Wire alt_url on existing EN pages (home, tabs, archives, categories, tags)
      wire_en_alt_urls(site, zh_cat_slugs, zh_tag_slugs)
    end

    private

    def normalize_zh_post(site, doc, en_by_basename, en_by_tid)
      basename = File.basename(doc.path)
      match = FILENAME_DATE_RE.match(basename)

      # Ensure date is parsed as Time
      if doc.data['date'].nil? && match
        doc.data['date'] = Jekyll::Utils.parse_date(match[1], "Invalid date in #{doc.path}")
      elsif doc.data['date'].is_a?(Date) && !doc.data['date'].is_a?(Time)
        doc.data['date'] = doc.data['date'].to_time
      elsif doc.data['date'].is_a?(String)
        doc.data['date'] = Jekyll::Utils.parse_date(doc.data['date'], "Invalid date in #{doc.path}")
      end

      doc.data['lang'] ||= 'zh-CN'

      # Compute git last_modified_at matching _plugins/posts-lastmod-hook.rb
      commit_num = `git rev-list --count HEAD "#{doc.path}" 2>/dev/null`.strip
      if commit_num.to_i > 1
        lastmod = `git log -1 --pretty="%ad" --date=iso "#{doc.path}" 2>/dev/null`.strip
        doc.data['last_modified_at'] = lastmod unless lastmod.empty?
      end

      # Pair with EN post by exact basename or translation_id
      tid = doc.data['translation_id']
      en_post = en_by_basename[basename] || (tid && en_by_tid[tid])

      if en_post
        target_permalink = "/zh#{en_post.url}"
        set_permalink(doc, target_permalink)

        shared_tid = tid || en_post.data['translation_id'] || en_post.url.gsub(%r{\A/posts/|/\z}, '')
        doc.data['translation_id'] = shared_tid
        en_post.data['translation_id'] = shared_tid

        doc.data['alt_url'] = en_post.url
        doc.data['alt_lang'] = 'en'
        doc.data['alt_title'] = en_post.data['title']

        en_post.data['alt_url'] = doc.url
        en_post.data['alt_lang'] = 'zh-CN'
        en_post.data['alt_title'] = doc.data['title']
      else
        raw_slug = match ? match[2] : File.basename(doc.path, '.*')
        slug = Jekyll::Utils.slugify(raw_slug, mode: 'pretty')
        set_permalink(doc, "/zh/posts/#{slug}/")
        doc.data['translation_id'] ||= slug
      end
    end

    def set_permalink(doc, permalink)
      doc.data['permalink'] = permalink
      doc.instance_variable_set(:@url, nil)
      doc.instance_variable_set(:@destination, nil)
    end

    def generate_zh_home_pages(site, zh_posts)
      per_page = (site.config['paginate'] || 10).to_i
      pinned = zh_posts.select { |p| p.data['pin'] == true }
      normal = zh_posts.reject { |p| p.data['pin'] == true }
      ordered = pinned + normal

      total_pages = [(ordered.length.to_f / per_page).ceil, 1].max

      (1..total_pages).each do |page_num|
        dir = page_num == 1 ? 'zh' : File.join('zh', "page#{page_num}")
        page = Jekyll::PageWithoutAFile.new(site, site.source, dir, 'index.html')
        slice = ordered.slice((page_num - 1) * per_page, per_page) || []

        prev_path = if page_num == 1
                      nil
                    elsif page_num == 2
                      '/zh/'
                    else
                      "/zh/page#{page_num - 1}/"
                    end
        next_path = page_num < total_pages ? "/zh/page#{page_num + 1}/" : nil
        en_alt = page_num == 1 ? '/' : "/page#{page_num}/"

        page.data.merge!(
          'layout' => 'home',
          'lang' => 'zh-CN',
          'title' => site.config['title'],
          'description' => site.config['description_zh'] || site.config['description'],
          'alt_url' => en_alt,
          'zh_paginator' => {
            'page' => page_num,
            'per_page' => per_page,
            'total_pages' => total_pages,
            'total_posts' => ordered.length,
            'posts' => slice,
            'previous_page' => page_num > 1 ? page_num - 1 : nil,
            'previous_page_path' => prev_path,
            'next_page' => page_num < total_pages ? page_num + 1 : nil,
            'next_page_path' => next_path,
            'base_path' => '/zh'
          }
        )
        site.pages << page
      end
    end

    def generate_zh_tab_pages(site)
      tabs = [
        { dir: 'zh/archives', layout: 'archives', title: '归档', alt_url: '/archives/' },
        { dir: 'zh/categories', layout: 'categories', title: '分类', alt_url: '/categories/' },
        { dir: 'zh/tags', layout: 'tags', title: '标签', alt_url: '/tags/' }
      ]

      tabs.each do |spec|
        page = Jekyll::PageWithoutAFile.new(site, site.source, spec[:dir], 'index.html')
        page.data.merge!(
          'layout' => spec[:layout],
          'lang' => 'zh-CN',
          'title' => spec[:title],
          'dynamic_title' => true,
          'alt_url' => spec[:alt_url]
        )
        site.pages << page
      end
    end

    def generate_zh_taxonomy_pages(site, map, dir_name, layout_name, en_slugs, en_fallback)
      # Merge tags/categories that share the same slug (e.g. "NCCL" vs "nccl")
      by_slug = {}
      map.each do |name, posts|
        slug = slug_for(name)
        if by_slug[slug]
          existing = by_slug[slug]
          combined = (existing[:posts] + posts).uniq
          existing[:posts] = combined.sort do |a, b|
            cmp = b.date <=> a.date
            cmp.zero? ? File.basename(b.path) <=> File.basename(a.path) : cmp
          end
        else
          by_slug[slug] = { name: name, posts: posts.dup }
        end
      end

      by_slug.each do |slug, entry|
        dir = File.join('zh', dir_name, slug)
        page = Jekyll::PageWithoutAFile.new(site, site.source, dir, 'index.html')
        page.data.merge!(
          'layout' => layout_name,
          'lang' => 'zh-CN',
          'title' => entry[:name],
          'posts' => entry[:posts],
          'alt_url' => en_slugs[slug] || en_fallback
        )
        site.pages << page
      end
    end

    def wire_en_alt_urls(site, zh_cat_slugs, zh_tag_slugs)
      site.pages.each do |page|
        next if page.data['lang'] == 'zh-CN' || page.data['alt_url']

        case page.url
        when '/', '/index.html'
          page.data['alt_url'] = '/zh/'
        when %r{\A/categories/([^/]+)/\z}
          slug = CGI.unescape(Regexp.last_match(1))
          page.data['alt_url'] = zh_cat_slugs[slug] || '/zh/categories/'
        when %r{\A/tags/([^/]+)/\z}
          slug = CGI.unescape(Regexp.last_match(1))
          page.data['alt_url'] = zh_tag_slugs[slug] || '/zh/tags/'
        end
      end

      tabs_col = site.collections['tabs']
      return unless tabs_col

      tabs_col.docs.each do |tab|
        next if tab.data['alt_url']

        tab.data['alt_url'] = "/zh#{tab.url}"
      end
    end

    def slug_for(name)
      Jekyll::Utils.slugify(name.to_s)
    end

    def url_slug(name)
      CGI.escape(slug_for(name)).gsub('+', '%20')
    end
  end
end
